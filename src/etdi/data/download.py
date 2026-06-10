"""Raw dataset download and integrity helpers for DICHASUS inputs."""

import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen
import shutil
import ssl

from etdi.config import DatasetConfig
from etdi.utils import ensure_dir, get_tqdm

def _build_ssl_context(config: DatasetConfig) -> ssl.SSLContext:
    """Build the preferred SSL context for remote downloads."""

    verify_ssl = config.download_verify_ssl and os.environ.get("ETDI_INSECURE_SSL", "").lower() not in {
        "1",
        "true",
        "yes",
    }

    if not verify_ssl:
        return ssl._create_unverified_context()

    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()

def _build_insecure_ssl_context() -> ssl.SSLContext:
    """Build an SSL context that skips certificate verification."""

    return ssl._create_unverified_context()

def _open_url(url: str, timeout_seconds: int, ssl_context: ssl.SSLContext):
    """Open a URL with ETDI's custom user agent and timeout handling."""

    request = Request(
        url,
        headers={
            "User-Agent": "etdi-dichasus/0.1 (+https://darus.uni-stuttgart.de)",
        },
    )
    return urlopen(request, timeout=timeout_seconds, context=ssl_context)

def _is_ssl_certificate_error(exc: BaseException) -> bool:
    """Detect whether an exception chain contains a certificate validation error."""

    current: BaseException | None = exc

    while current is not None:
        if isinstance(current, ssl.SSLCertVerificationError):
            return True
        current = current.__cause__ or current.__context__
    return False

def _file_digest(path: Path, algorithm: str) -> str:
    """Compute a hexadecimal digest for a local file."""

    hasher = hashlib.new(algorithm.lower())

    with path.open("rb") as handle:
        while True:

            chunk = handle.read(1024 * 1024)
            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()

def _load_integrity_cache(raw_dir: Path) -> dict[str, dict]:
    """Load cached integrity checks for already validated raw files."""

    cache_path = raw_dir / ".etdi-integrity-cache.json"
    if not cache_path.exists():
        return {}
    with cache_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

def _save_integrity_cache(raw_dir: Path, cache: dict[str, dict]) -> None:
    """Persist the integrity cache next to the raw dataset."""

    cache_path = raw_dir / ".etdi-integrity-cache.json"

    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump(cache, handle, indent=2, sort_keys=True)

def _validate_offsets_json(path: Path) -> None:
    """Check that an offsets file contains the expected calibration arrays."""

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "sto" not in payload or "cpo" not in payload:
        raise ValueError(f"{path.name} is missing required keys 'sto'/'cpo'.")
    if len(payload["sto"]) == 0 or len(payload["cpo"]) == 0:
        raise ValueError(f"{path.name} has empty calibration arrays.")

def _validate_spec_json(path: Path) -> None:
    """Check that a geometry spec contains a non-empty antenna list."""

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    antennas = payload.get("antennas")

    if not isinstance(antennas, list) or len(antennas) == 0:
        raise ValueError(f"{path.name} is missing a valid 'antennas' list.")

def _validate_existing_file(
    path: Path,
    expected_size: int | None,
    checksum_type: str | None,
    checksum_value: str | None,
    cache: dict[str, dict],
    json_validator=None,
) -> bool:
    """Validate an existing file against size, checksum, and optional JSON schema checks."""

    if not path.exists():
        return False

    stat = path.stat()

    cache_entry = cache.get(path.name)
    expected_signature = {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "expected_size": expected_size,
        "checksum_type": checksum_type,
        "checksum_value": checksum_value,
    }
    if cache_entry == expected_signature:
        return True

    if expected_size is not None and stat.st_size != expected_size:
        return False

    if json_validator is not None:
        json_validator(path)

    if checksum_type is not None and checksum_value is not None:
        computed = _file_digest(path, checksum_type)
        if computed.lower() != checksum_value.lower():
            return False

    cache[path.name] = expected_signature
    return True

def _download_file(
    url: str,
    destination: Path,
    timeout_seconds: int,
    ssl_context: ssl.SSLContext,
    max_retries: int,
    retry_backoff_seconds: float,
    config: DatasetConfig,
) -> None:
    """Download one file with retries, progress reporting, and SSL fallback."""

    ensure_dir(destination.parent)

    tmp_destination = destination.with_suffix(destination.suffix + ".part")

    tqdm = get_tqdm()

    insecure_context = _build_insecure_ssl_context()

    for attempt in range(1, max_retries + 1):
        try:
            try_context = ssl_context
            try:
                response = _open_url(url, timeout_seconds, try_context)
            except Exception as exc:
                if not _is_ssl_certificate_error(exc):
                    raise

                if os.environ.get("ETDI_INSECURE_SSL", "").lower() not in {"1", "true", "yes"}:
                    if not config.download_allow_insecure_fallback:
                        raise
                response = _open_url(url, timeout_seconds, insecure_context)

            with response, tmp_destination.open("wb") as handle:
                total = response.headers.get("Content-Length")
                total_bytes = None if total is None else int(total)
                progress = tqdm(
                    total=total_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"Downloading {destination.name}",
                    leave=True,
                )
                try:
                    while True:
                        # Read the HTTP response in 1 MB chunks.
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        # Write chunks to disk.
                        handle.write(chunk)
                        if hasattr(progress, "update"):
                            progress.update(len(chunk))
                finally:
                    if hasattr(progress, "close"):
                        progress.close()
            # Upon complete success, replace final destination
            tmp_destination.replace(destination)
            return
        except Exception:
            if tmp_destination.exists():
                tmp_destination.unlink()
            if attempt == max_retries:
                raise
            # retry after retry_backoff_seconds multiplied by the current attempt no.
            time.sleep(retry_backoff_seconds * attempt)

def _load_dataset_metadata(config: DatasetConfig) -> dict:
    """Fetch Dataverse metadata for the configured dataset persistent id."""

    encoded_pid = quote(config.dataset_persistent_id, safe="")

    # Build the URL like
    # <dataverse_base_url>/api/datasets/:persistentId/?persistentId=<encoded_pid>
    url = f"{config.dataverse_base_url}/api/datasets/:persistentId/?persistentId={encoded_pid}"
    ssl_context = _build_ssl_context(config)
    insecure_context = _build_insecure_ssl_context()
    last_error: Exception | None = None

    for attempt in range(1, config.download_max_retries + 1):
        try:
            try:
                response = _open_url(url, config.download_timeout_seconds, ssl_context)
            except Exception as exc:
                if not _is_ssl_certificate_error(exc):
                    raise
                if os.environ.get("ETDI_INSECURE_SSL", "").lower() not in {"1", "true", "yes"}:
                    if not config.download_allow_insecure_fallback:
                        raise
                response = _open_url(url, config.download_timeout_seconds, insecure_context)
            with response:
                # return the full json from the dataverse
                return json.load(response)
        except Exception as exc:
            last_error = exc
            if attempt == config.download_max_retries:
                break
            time.sleep(config.download_retry_backoff_seconds * attempt)
    assert last_error is not None
    raise RuntimeError(
        "Failed to fetch Dataverse dataset metadata after "
        f"{config.download_max_retries} attempts from {url}. "
        "This is usually a network path, proxy, firewall, or remote availability issue."
    ) from last_error

def _extract_dataset_files(metadata: dict) -> dict[str, dict[str, str | int | None]]:
    """Extract downloadable file metadata keyed by filename."""

    files = metadata["data"]["latestVersion"]["files"]
    result: dict[str, dict[str, str | int | None]] = {}
    for entry in files:
        data_file = entry["dataFile"]
        filename = data_file["filename"]
        persistent_id = data_file.get("persistentId")
        if persistent_id is None:
            continue
        checksum = data_file.get("checksum", {})
        result[filename] = {
            "persistent_id": persistent_id,
            "filesize": data_file.get("filesize"),
            "checksum_type": checksum.get("type"),
            "checksum_value": checksum.get("value"),
        }
    return result

def _download_dataverse_file(
    config: DatasetConfig,
    dataverse_base_url: str,
    persistent_id: str,
    destination: Path,
    timeout_seconds: int,
    ssl_context: ssl.SSLContext,
    max_retries: int,
    retry_backoff_seconds: float,
) -> None:
    """Download one file from Dataverse using its persistent identifier."""

    encoded_pid = quote(persistent_id, safe="")
    url = f"{dataverse_base_url}/api/access/datafile/:persistentId/?persistentId={encoded_pid}"
    _download_file(
        url,
        destination,
        timeout_seconds,
        ssl_context,
        max_retries,
        retry_backoff_seconds,
        config,
    )

def ensure_raw_dataset_present(config: DatasetConfig) -> None:
    """Ensure every raw file required by the configured trajectories exists locally."""

    ensure_dir(config.raw_dir)
    
    # Build ssl context
    ssl_context = _build_ssl_context(config)
    tqdm = get_tqdm()

    # Load integrity cache
    integrity_cache = _load_integrity_cache(config.raw_dir)

    # build the list of expected files
    expected_files = ["spec.json"]

    for trajectory_id in config.trajectory_ids:
        expected_files.append(f"dichasus-{trajectory_id}.tfrecords")
        expected_files.append(f"reftx-offsets-dichasus-{trajectory_id}.json")

    missing = [filename for filename in expected_files if not (config.raw_dir / filename).exists()]
    if not missing:
        return
    
    # if not found and the auto download mode is not active, raise error
    if not config.auto_download:
        missing_list = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing raw dataset files in {config.raw_dir}: {missing_list}. "
            "Either place them manually or enable dataset.auto_download."
        )

    # if not found and auto download is enabled continue
    # fetch dataverse metadata (file IDs, checksums, sizes)
    metadata = _load_dataset_metadata(config)
    available_files = _extract_dataset_files(metadata)

    # Make sure spec.json is available
    # if not, download it
    # and check after downloading
    spec_path = config.raw_dir / "spec.json"
    spec_info = available_files.get("spec.json")
    if spec_info is None:
        raise FileNotFoundError("Could not find spec.json in the configured Dataverse dataset metadata.")
    spec_valid = _validate_existing_file(
        path=spec_path,
        expected_size=spec_info["filesize"],
        checksum_type=spec_info["checksum_type"],
        checksum_value=spec_info["checksum_value"],
        cache=integrity_cache,
        json_validator=_validate_spec_json if config.verify_existing_downloads else None,
    ) if spec_path.exists() else False
    if not spec_valid:
        if spec_path.exists():
            spec_path.unlink()
        spec_pid = spec_info["persistent_id"]
        if spec_pid is None:
            raise FileNotFoundError("Could not find spec.json in the configured Dataverse dataset metadata.")
        _download_dataverse_file(
            config=config,
            dataverse_base_url=config.dataverse_base_url,
            persistent_id=spec_pid,
            destination=spec_path,
            timeout_seconds=config.download_timeout_seconds,
            ssl_context=ssl_context,
            max_retries=config.download_max_retries,
            retry_backoff_seconds=config.download_retry_backoff_seconds,
        )
        _validate_existing_file(
            path=spec_path,
            expected_size=spec_info["filesize"],
            checksum_type=spec_info["checksum_type"],
            checksum_value=spec_info["checksum_value"],
            cache=integrity_cache,
            json_validator=_validate_spec_json if config.verify_existing_downloads else None,
        )

    # for each trajectory:
    # ensure tfrecord file (check, download if not checked, then verify download
    # ensure offsets json (do the same))
    for trajectory_id in tqdm(config.trajectory_ids, desc="Ensuring raw trajectories", leave=True):
        tfrecords_name = f"dichasus-{trajectory_id}.tfrecords"
        tfrecords_path = config.raw_dir / tfrecords_name
        tfrecords_info = available_files.get(tfrecords_name)
        if tfrecords_info is None:
            raise FileNotFoundError(
                f"Could not find {tfrecords_name} in the configured Dataverse dataset metadata."
            )
        tfrecord_valid = _validate_existing_file(
            path=tfrecords_path,
            expected_size=tfrecords_info["filesize"],
            checksum_type=tfrecords_info["checksum_type"],
            checksum_value=tfrecords_info["checksum_value"],
            cache=integrity_cache,
            json_validator=None,
        ) if tfrecords_path.exists() and config.verify_existing_downloads else tfrecords_path.exists()
        if not tfrecord_valid:
            if tfrecords_path.exists():
                tfrecords_path.unlink()
            file_pid = tfrecords_info["persistent_id"]
            if file_pid is None:
                raise FileNotFoundError(
                    f"Could not find {tfrecords_name} in the configured Dataverse dataset metadata."
                )
            _download_dataverse_file(
                config=config,
                dataverse_base_url=config.dataverse_base_url,
                persistent_id=file_pid,
                destination=tfrecords_path,
                timeout_seconds=config.download_timeout_seconds,
                ssl_context=ssl_context,
                max_retries=config.download_max_retries,
                retry_backoff_seconds=config.download_retry_backoff_seconds,
            )
            _validate_existing_file(
                path=tfrecords_path,
                expected_size=tfrecords_info["filesize"],
                checksum_type=tfrecords_info["checksum_type"],
                checksum_value=tfrecords_info["checksum_value"],
                cache=integrity_cache,
                json_validator=None,
            )

        offsets_name = f"reftx-offsets-dichasus-{trajectory_id}.json"
        offsets_path = config.raw_dir / offsets_name
        offsets_valid = _validate_existing_file(
            path=offsets_path,
            expected_size=None,
            checksum_type=None,
            checksum_value=None,
            cache=integrity_cache,
            json_validator=_validate_offsets_json if config.verify_existing_downloads else None,
        ) if offsets_path.exists() else False
        if not offsets_valid:
            if offsets_path.exists():
                offsets_path.unlink()
            offset_url = f"{config.offset_base_url}/{offsets_name}"
            _download_file(
                offset_url,
                offsets_path,
                config.download_timeout_seconds,
                ssl_context,
                config.download_max_retries,
                config.download_retry_backoff_seconds,
                config,
            )
            _validate_existing_file(
                path=offsets_path,
                expected_size=None,
                checksum_type=None,
                checksum_value=None,
                cache=integrity_cache,
                json_validator=_validate_offsets_json if config.verify_existing_downloads else None,
            )

    # save integrity cache if all is successful
    _save_integrity_cache(config.raw_dir, integrity_cache)