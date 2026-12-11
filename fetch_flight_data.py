#!/usr/bin/env python3
"""
OpenSky Flight Data Fetcher (Historical /states/all)
Fetches state vectors from OpenSky Network, saves them to a single-file per-bbox cache,
and tracks detailed metrics.

Usage:
    python fetch_flight_data.py [--lookback-min 20] [--step-sec 15]
"""

import argparse
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import requests

try:
    import gc

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tqdm import tqdm
except ImportError as e:
    sys.exit(
        f"❌ Missing dependency: {e}. Please ensure you are using the project virtualenv."
    )

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CACHE_DIR = os.path.join(SCRIPT_DIR, "flight_data_cache")
DEFAULT_CREDS_FILE = os.path.join(SCRIPT_DIR, "credentials.json")

# Canonical Arrow schema shared by every daily partition so pq.read_table(dataset_dir)
# always merges partitions cleanly and numeric columns stay compact float32 on disk.
CACHE_SCHEMA = pa.schema(
    [
        pa.field("icao24", pa.string()),
        pa.field("callsign", pa.string()),
        pa.field("timestamp", pa.int64()),
        pa.field("latitude", pa.float32()),
        pa.field("longitude", pa.float32()),
        pa.field("altitude", pa.float32()),
        pa.field("velocity", pa.float32()),
        pa.field("track", pa.float32()),
        pa.field("vertical_rate", pa.float32()),
        pa.field("on_ground", pa.bool_()),
        pa.field("category", pa.float32()),
    ]
)

FLOAT32_COLS = (
    "latitude",
    "longitude",
    "altitude",
    "velocity",
    "track",
    "vertical_rate",
    "category",
)

DEDUP_SUBSET = ["icao24", "timestamp", "latitude", "longitude"]


def _utc_day_from_ts(ts: int) -> str:
    """Returns UTC date string 'YYYY-MM-DD' for an epoch timestamp."""
    return datetime.fromtimestamp(int(ts), tz=UTC).strftime("%Y-%m-%d")


def _utc_days_in_range(start_ts: int, end_ts: int) -> list[str]:
    """Returns all UTC 'YYYY-MM-DD' date strings overlapping [start_ts, end_ts]."""
    start_day = datetime.fromtimestamp(int(start_ts), tz=UTC).date()
    end_day = datetime.fromtimestamp(int(end_ts), tz=UTC).date()
    if start_day > end_day:
        start_day, end_day = end_day, start_day
    days = []
    cur = start_day
    while cur <= end_day:
        days.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return days


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Enforces canonical column set and compact dtypes (float32, int64, bool, str)."""
    if df.empty:
        return pd.DataFrame(
            {
                "icao24": pd.Series(dtype="object"),
                "callsign": pd.Series(dtype="object"),
                "timestamp": pd.Series(dtype="int64"),
                "latitude": pd.Series(dtype="float32"),
                "longitude": pd.Series(dtype="float32"),
                "altitude": pd.Series(dtype="float32"),
                "velocity": pd.Series(dtype="float32"),
                "track": pd.Series(dtype="float32"),
                "vertical_rate": pd.Series(dtype="float32"),
                "on_ground": pd.Series(dtype="bool"),
                "category": pd.Series(dtype="float32"),
            }
        )

    out = pd.DataFrame(index=df.index)
    out["icao24"] = (
        df["icao24"].fillna("").astype(str) if "icao24" in df.columns else ""
    )
    out["callsign"] = (
        df["callsign"].fillna("N/A").astype(str) if "callsign" in df.columns else "N/A"
    )
    out["timestamp"] = (
        df["timestamp"].astype(np.int64) if "timestamp" in df.columns else np.int64(0)
    )
    for col in FLOAT32_COLS:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
        else:
            out[col] = np.float32(np.nan)
    out["on_ground"] = (
        df["on_ground"].fillna(False).astype(bool)
        if "on_ground" in df.columns
        else False
    )
    return out


def _write_partition_file(
    day_path: str,
    df_day: pd.DataFrame,
    queried_ts: set[int],
):
    """Writes a single daily Parquet partition atomically with footer metadata."""
    df_norm = _normalize_dataframe(df_day)
    if not df_norm.empty:
        df_norm = df_norm.drop_duplicates(subset=DEDUP_SUBSET)

    unique_icao24 = (
        sorted(df_norm["icao24"].dropna().astype(str).unique().tolist())
        if not df_norm.empty
        else []
    )

    table = pa.Table.from_pandas(df_norm, schema=CACHE_SCHEMA, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"queried_ts"] = json.dumps(sorted(int(t) for t in queried_ts)).encode("utf-8")
    meta[b"unique_icao24"] = json.dumps(unique_icao24).encode("utf-8")
    table = table.replace_schema_metadata(meta)

    os.makedirs(os.path.dirname(day_path), exist_ok=True)
    tmp_path = f"{day_path}.tmp.{os.getpid()}"
    try:
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, day_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


class OpenSkyTokenManager:
    """Handles OpenSky OAuth2 token exchange and automatic proactive refresh."""

    TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
    TOKEN_REFRESH_MARGIN = 30  # Refresh 30 seconds prior to expiry

    def __init__(
        self,
        client_id: str = "",
        client_secret: str = "",
        credentials_file: str = DEFAULT_CREDS_FILE,
    ):
        self.client_id = (
            client_id.strip() or os.environ.get("OPENSKY_CLIENT_ID", "").strip()
        )
        self.client_secret = (
            client_secret.strip() or os.environ.get("OPENSKY_CLIENT_SECRET", "").strip()
        )
        if not (self.client_id and self.client_secret) and os.path.exists(
            credentials_file
        ):
            try:
                with open(credentials_file, "r", encoding="utf-8") as f:
                    _c = json.load(f)
                    self.client_id = (
                        self.client_id
                        or _c.get("clientId")
                        or _c.get("client_id")
                        or ""
                    ).strip()
                    self.client_secret = (
                        self.client_secret
                        or _c.get("clientSecret")
                        or _c.get("client_secret")
                        or ""
                    ).strip()
            except (json.JSONDecodeError, OSError, KeyError) as e:
                print(f"⚠️ Could not load credentials from {credentials_file}: {e}")

        self.token = None
        self.expires_at = None

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def get_token(self) -> str | None:
        """Returns a valid OAuth2 Bearer token, refreshing if necessary."""
        if not self.is_configured:
            return None
        if self.token and self.expires_at and datetime.now() < self.expires_at:
            return self.token
        return self._refresh()

    def _refresh(self) -> str | None:
        """Requests a new access token using client_credentials flow."""
        try:
            r = requests.post(
                self.TOKEN_URL,
                data={
                    "grant_type": "client_credentials",
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                },
                timeout=10,
            )
            if r.status_code == 200:
                data = r.json()
                self.token = data["access_token"]
                expires_in = data.get("expires_in", 1800)
                self.expires_at = datetime.now() + timedelta(
                    seconds=expires_in - self.TOKEN_REFRESH_MARGIN
                )
                return self.token
            else:
                print(
                    f"⚠️ OpenSky OAuth2 Authentication Failed (HTTP {r.status_code}): {r.text[:120]}"
                )
                return None
        except requests.RequestException as e:
            print(f"❌ Failed to reach OpenSky Auth server: {e}")
            return None

    def headers(self) -> dict[str, str]:
        """Returns authorization headers if configured."""
        token = self.get_token()
        headers = {"User-Agent": "OpenSkyFlightDataDaemon/2.0 (Automated Ingestion)"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers


class OpenSkyBBoxCache:
    """Manages a daily-partitioned Parquet dataset directory per bounding box.

    Layout:
        flight_data_cache/bbox-lat-...-lon-....parquet/
            2026-08-26.parquet
            2026-08-27.parquet
            ...

    Naming the dataset directory with the `.parquet` suffix keeps it 100%
    compatible with `pq.read_table(path)` and enclosing-cache discovery while
    ensuring periodic fetches only read/rewrite the 1-2 UTC days touched.
    """

    def __init__(self, cache_dir: str = DEFAULT_CACHE_DIR):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def get_cache_path(
        self, lat_min: float, lat_max: float, lon_min: float, lon_max: float
    ) -> str:
        lat_min_s = f"{lat_min:.4f}".replace(".", "_")
        lat_max_s = f"{lat_max:.4f}".replace(".", "_")
        lon_min_s = f"{lon_min:.4f}".replace(".", "_")
        lon_max_s = f"{lon_max:.4f}".replace(".", "_")
        fname = f"bbox-lat-{lat_min_s}-{lat_max_s}-lon-{lon_min_s}-{lon_max_s}.parquet"
        return os.path.join(self.cache_dir, fname)

    def _day_file_path(self, cache_path: str, day_str: str) -> str:
        return os.path.join(cache_path, f"{day_str}.parquet")

    def _list_day_files(self, cache_path: str) -> list[str]:
        if not os.path.isdir(cache_path):
            return []
        return sorted(
            os.path.join(cache_path, f)
            for f in os.listdir(cache_path)
            if f.endswith(".parquet") and not f.startswith(".") and ".part_" not in f
        )

    def _read_day_metadata(
        self, day_path: str
    ) -> tuple[int, set[int], set[str] | None]:
        """Reads row count, queried_ts, and unique_icao24 from a day file's Parquet footer."""
        pf_meta = pq.read_metadata(day_path)
        kv = pf_meta.metadata or {}

        raw_queried = kv.get(b"queried_ts")
        if raw_queried is not None:
            queried_ts = set(json.loads(raw_queried.decode("utf-8")))
        else:
            ts_tbl = pq.read_table(day_path, columns=["timestamp"])
            queried_ts = (
                {int(t) for t in ts_tbl.column("timestamp").unique().to_pylist()}
                if ts_tbl.num_rows > 0
                else set()
            )
            del ts_tbl

        raw_icao = kv.get(b"unique_icao24")
        unique_icao = (
            set(json.loads(raw_icao.decode("utf-8"))) if raw_icao is not None else None
        )
        return pf_meta.num_rows, queried_ts, unique_icao

    def ensure_partitioned(
        self, lat_min: float, lat_max: float, lon_min: float, lon_max: float
    ) -> str:
        """Migrates a legacy single-file bbox Parquet cache into daily partitions.

        Streams one row group at a time so peak memory stays low (~100 MB instead
        of loading the entire multi-million-row history into RAM).
        """
        path = self.get_cache_path(lat_min, lat_max, lon_min, lon_max)
        if not os.path.isfile(path):
            return path

        print(
            f"🔄 Migrating legacy single-file cache '{os.path.basename(path)}' "
            f"to daily-partitioned Parquet directory..."
        )
        staging_dir = f"{path}.migrating.{os.getpid()}"
        backup_path = f"{path}.legacy_backup.{os.getpid()}"
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir)
        os.makedirs(staging_dir, exist_ok=True)

        try:
            pf = pq.ParquetFile(path)
            orig_rows = pf.metadata.num_rows
            kv = pf.metadata.metadata or {}
            raw_queried = kv.get(b"queried_ts", b"[]").decode("utf-8")
            legacy_queried_ts = json.loads(raw_queried)

            # Group all legacy queried_ts by UTC day so even zero-row days are preserved.
            queried_by_day: dict[str, set[int]] = defaultdict(set)
            for ts in legacy_queried_ts:
                queried_by_day[_utc_day_from_ts(ts)].add(int(ts))

            part_files_by_day: dict[str, list[str]] = defaultdict(list)

            # Pass 1: Stream 1 row group at a time, normalize to float32, and spill per-day chunks.
            for rg_idx in range(pf.num_row_groups):
                rg_table = pf.read_row_group(rg_idx)
                df_rg = _normalize_dataframe(rg_table.to_pandas())
                del rg_table

                if df_rg.empty:
                    continue

                day_series = pd.to_datetime(
                    df_rg["timestamp"], unit="s", utc=True
                ).dt.strftime("%Y-%m-%d")
                for day_str, df_chunk in df_rg.groupby(day_series, sort=False):
                    part_path = os.path.join(
                        staging_dir, f"{day_str}.part_{rg_idx:04d}.parquet"
                    )
                    chunk_table = pa.Table.from_pandas(
                        df_chunk, schema=CACHE_SCHEMA, preserve_index=False
                    )
                    pq.write_table(chunk_table, part_path)
                    part_files_by_day[str(day_str)].append(part_path)
                    del chunk_table

                del df_rg, day_series
                gc.collect()

            del pf

            # Pass 2: Compact each UTC day independently (1 day in RAM at a time).
            all_days = sorted(
                set(part_files_by_day.keys()) | set(queried_by_day.keys())
            )
            migrated_rows = 0

            for day_str in all_days:
                parts = part_files_by_day.get(day_str, [])
                if parts:
                    tables = [pq.read_table(p) for p in parts]
                    day_table = (
                        pa.concat_tables(tables) if len(tables) > 1 else tables[0]
                    )
                    del tables
                    df_day = day_table.to_pandas()
                    del day_table
                else:
                    df_day = pd.DataFrame()

                day_queried = queried_by_day.get(day_str, set())
                if not day_queried and not df_day.empty:
                    day_queried = set(df_day["timestamp"].astype(int).unique().tolist())

                final_day_path = os.path.join(staging_dir, f"{day_str}.parquet")
                _write_partition_file(final_day_path, df_day, day_queried)
                migrated_rows += pq.read_metadata(final_day_path).num_rows

                for p in parts:
                    os.remove(p)

                del df_day
                gc.collect()

            # Atomic swap: move legacy file aside, put partitioned dir in place, drop backup.
            os.replace(path, backup_path)
            try:
                os.replace(staging_dir, path)
            except Exception:
                # Roll back if moving staging directory into place failed.
                if not os.path.exists(path) and os.path.exists(backup_path):
                    os.replace(backup_path, path)
                raise

            os.remove(backup_path)
            print(
                f"✅ Migrated {orig_rows:,} -> {migrated_rows:,} deduplicated rows "
                f"across {len(all_days)} daily partitions."
            )
            return path
        except Exception:
            if os.path.exists(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def load_queried_ts_for_days(
        self,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        days: list[str],
    ) -> set[int]:
        """Reads queried timestamps only for the requested UTC dates (footer metadata only)."""
        path = self.ensure_partitioned(lat_min, lat_max, lon_min, lon_max)
        if not os.path.isdir(path):
            return set()

        queried: set[int] = set()
        for day_str in days:
            day_path = self._day_file_path(path, day_str)
            if not os.path.exists(day_path):
                continue
            try:
                _, day_q, _ = self._read_day_metadata(day_path)
                queried.update(day_q)
            except (pa.ArrowInvalid, OSError, ValueError, KeyError) as e:
                print(f"⚠️ Could not read partition metadata {day_str}.parquet: {e}")
        return queried

    def upsert_day_partitions(
        self,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        new_records: list[dict],
        new_queried_ts: set[int],
    ):
        """Merges new records and queried timestamps into only the affected UTC day files."""
        path = self.ensure_partitioned(lat_min, lat_max, lon_min, lon_max)
        os.makedirs(path, exist_ok=True)

        records_by_day: dict[str, list[dict]] = defaultdict(list)
        for rec in new_records:
            records_by_day[_utc_day_from_ts(rec["timestamp"])].append(rec)

        queried_by_day: dict[str, set[int]] = defaultdict(set)
        for ts in new_queried_ts:
            queried_by_day[_utc_day_from_ts(ts)].add(int(ts))

        touched_days = sorted(set(records_by_day.keys()) | set(queried_by_day.keys()))
        for day_str in touched_days:
            day_path = self._day_file_path(path, day_str)
            existing_df = pd.DataFrame()
            existing_queried: set[int] = set()

            if os.path.exists(day_path):
                try:
                    _, existing_queried, _ = self._read_day_metadata(day_path)
                    tbl = pq.read_table(day_path)
                    existing_df = tbl.to_pandas()
                    del tbl
                except (pa.ArrowInvalid, OSError, ValueError, KeyError) as e:
                    print(f"⚠️ Could not read partition {day_str}.parquet: {e}")

            day_new_records = records_by_day.get(day_str, [])
            if day_new_records:
                df_new = _normalize_dataframe(pd.DataFrame(day_new_records))
                df_merged = (
                    pd.concat(
                        [_normalize_dataframe(existing_df), df_new], ignore_index=True
                    )
                    if not existing_df.empty
                    else df_new
                )
            else:
                df_merged = existing_df

            merged_queried = existing_queried | queried_by_day.get(day_str, set())
            try:
                _write_partition_file(day_path, df_merged, merged_queried)
            except (pa.ArrowInvalid, OSError, ValueError) as e:
                print(f"⚠️ Could not write partition {day_str}.parquet: {e}")

            del existing_df, df_merged
            gc.collect()

    def read_window(
        self,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        start_ts: int,
        end_ts: int,
        margin: float,
    ) -> pd.DataFrame:
        """Reads only the partitions overlapping [start_ts - 5, end_ts + 5] with pushdown filters."""
        path = self.ensure_partitioned(lat_min, lat_max, lon_min, lon_max)
        if not os.path.isdir(path):
            return pd.DataFrame()

        days = _utc_days_in_range(start_ts - 5, end_ts + 5)
        day_files = [
            self._day_file_path(path, d)
            for d in days
            if os.path.exists(self._day_file_path(path, d))
        ]
        if not day_files:
            return pd.DataFrame()

        filters = [
            ("timestamp", ">=", int(start_ts - 5)),
            ("timestamp", "<=", int(end_ts + 5)),
            ("latitude", ">=", float(lat_min - margin)),
            ("latitude", "<=", float(lat_max + margin)),
            ("longitude", ">=", float(lon_min - margin)),
            ("longitude", "<=", float(lon_max + margin)),
        ]

        frames = []
        for day_path in day_files:
            try:
                tbl = pq.read_table(day_path, filters=filters)
                if tbl.num_rows > 0:
                    frames.append(tbl.to_pandas())
                del tbl
            except (pa.ArrowInvalid, OSError, ValueError) as e:
                print(f"⚠️ Could not read window from {os.path.basename(day_path)}: {e}")

        if not frames:
            return pd.DataFrame()

        df_res = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        return df_res.drop_duplicates(subset=DEDUP_SUBSET)

    def get_store_summary(
        self, lat_min: float, lat_max: float, lon_min: float, lon_max: float
    ) -> tuple[int, int, set[int]]:
        """Returns (total_rows, unique_aircraft_count, all_queried_ts) using footer metadata only."""
        path = self.ensure_partitioned(lat_min, lat_max, lon_min, lon_max)
        if not os.path.isdir(path):
            return 0, 0, set()

        total_rows = 0
        all_queried: set[int] = set()
        all_icao: set[str] = set()

        for day_path in self._list_day_files(path):
            try:
                n_rows, day_q, day_icao = self._read_day_metadata(day_path)
                total_rows += n_rows
                all_queried.update(day_q)
                if day_icao is not None:
                    all_icao.update(day_icao)
                elif n_rows > 0:
                    icao_tbl = pq.read_table(day_path, columns=["icao24"])
                    all_icao.update(
                        str(x)
                        for x in icao_tbl.column("icao24").unique().to_pylist()
                        if x is not None
                    )
                    del icao_tbl
            except (pa.ArrowInvalid, OSError, ValueError, KeyError) as e:
                print(
                    f"⚠️ Could not inspect partition {os.path.basename(day_path)}: {e}"
                )

        return total_rows, len(all_icao), all_queried

    def load(
        self, lat_min: float, lat_max: float, lon_min: float, lon_max: float
    ) -> tuple[pd.DataFrame, set[int]]:
        """Loads all cached trajectory points and queried timestamps across all partitions."""
        path = self.ensure_partitioned(lat_min, lat_max, lon_min, lon_max)
        if not os.path.exists(path):
            return pd.DataFrame(), set()
        try:
            day_files = self._list_day_files(path)
            if not day_files:
                return pd.DataFrame(), set()

            table = pq.read_table(day_files)
            df = _normalize_dataframe(table.to_pandas())
            del table
            _, _, queried_ts = self.get_store_summary(
                lat_min, lat_max, lon_min, lon_max
            )
            gc.collect()
            return df, queried_ts
        except (pa.ArrowInvalid, OSError, ValueError, KeyError) as e:
            print(f"⚠️ Could not read cache {os.path.basename(path)}: {e}")
            return pd.DataFrame(), set()

    def save(
        self,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        df_combined: pd.DataFrame,
        queried_ts: set[int],
    ):
        """Saves a dataframe and queried timestamps split into daily partitions."""
        path = self.ensure_partitioned(lat_min, lat_max, lon_min, lon_max)
        os.makedirs(path, exist_ok=True)
        try:
            df_norm = _normalize_dataframe(df_combined)
            queried_by_day: dict[str, set[int]] = defaultdict(set)
            for ts in queried_ts:
                queried_by_day[_utc_day_from_ts(ts)].add(int(ts))

            groups: dict[str, pd.DataFrame] = {}
            if not df_norm.empty:
                day_series = pd.to_datetime(
                    df_norm["timestamp"], unit="s", utc=True
                ).dt.strftime("%Y-%m-%d")
                for day_str, df_day in df_norm.groupby(day_series, sort=False):
                    groups[str(day_str)] = df_day

            for day_str in sorted(set(groups.keys()) | set(queried_by_day.keys())):
                day_path = self._day_file_path(path, day_str)
                _write_partition_file(
                    day_path,
                    groups.get(day_str, pd.DataFrame()),
                    queried_by_day.get(day_str, set()),
                )
        except (pa.ArrowInvalid, OSError, ValueError) as e:
            print(f"⚠️ Could not write cache {os.path.basename(path)}: {e}")


class OpenSkyStatesFetcher:
    """Queries OpenSky Network historical state vectors exclusively via /states/all."""

    BASE_URL = "https://opensky-network.org/api"

    def __init__(
        self,
        client_id: str = "",
        client_secret: str = "",
        cache_dir: str = DEFAULT_CACHE_DIR,
        credentials_file: str = DEFAULT_CREDS_FILE,
    ):
        self.token_manager = OpenSkyTokenManager(
            client_id, client_secret, credentials_file
        )
        self.cache = OpenSkyBBoxCache(cache_dir)
        self.session = requests.Session()

    def fetch_states(
        self,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        start_ts: int,
        end_ts: int,
        time_step_sec: int = 15,
        use_cache: bool = True,
        active_start_hour: int = 5,
        active_end_hour: int = 23,
        use_local_tz: bool = True,
    ) -> pd.DataFrame:
        """Queries OpenSky /states/all across [start_ts, end_ts] within operating hours (5 AM - 11 PM), updating cache only for successful 200 OK responses."""
        start_ts = start_ts - (start_ts % 60)
        end_ts = end_ts - (end_ts % 60)

        dt_start_str = datetime.fromtimestamp(start_ts, tz=UTC).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
        dt_end_str = datetime.fromtimestamp(end_ts, tz=UTC).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
        cache_path = self.cache.get_cache_path(lat_min, lat_max, lon_min, lon_max)

        tz_name = datetime.now().astimezone().tzname() if use_local_tz else "UTC"
        print(
            f"🌐 Querying OpenSky /states/all for historical time range: {dt_start_str} -> {dt_end_str}"
        )
        print(
            f"📍 Bounding Box: [{lat_min:.4f}, {lat_max:.4f}] x [{lon_min:.4f}, {lon_max:.4f}]"
        )
        print(f"💾 Bbox Cache File: {os.path.basename(cache_path)}")
        print(
            f"🕒 Operating Hours: {active_start_hour:02d}:00 -> {active_end_hour:02d}:00 ({tz_name})"
        )

        if self.token_manager.is_configured:
            print(
                f"🔑 Using OpenSky OAuth2 Client Credentials (Client: {self.token_manager.client_id})."
            )
        else:
            print("👤 Running in Anonymous Mode (400 daily credits quota).")

        margin = 0.35
        window_days = _utc_days_in_range(start_ts - 5, end_ts + 5)

        all_timestamps = list(range(start_ts, end_ts + 1, time_step_sec))
        if not all_timestamps:
            all_timestamps = [start_ts]

        # Filter timestamps to operating hours (5:00 AM to 11:00 PM)
        def is_within_operating_hours(t_epoch: int) -> bool:
            dt = datetime.fromtimestamp(t_epoch, tz=UTC)
            if use_local_tz:
                dt = dt.astimezone()
            return active_start_hour <= dt.hour < active_end_hour

        timestamps = [t for t in all_timestamps if is_within_operating_hours(t)]

        if not timestamps:
            print(
                f"\n🌙 Outside operating hours ({active_start_hour:02d}:00 - {active_end_hour:02d}:00 {tz_name})."
            )
            print("💤 Skipping API calls during nighttime curfew.")
            if use_cache:
                return self.cache.read_window(
                    lat_min, lat_max, lon_min, lon_max, start_ts, end_ts, margin
                )
            return pd.DataFrame()

        # Load only the queried timestamps for the 1-2 UTC days overlapping this window.
        queried_ts = (
            self.cache.load_queried_ts_for_days(
                lat_min, lat_max, lon_min, lon_max, window_days
            )
            if use_cache
            else set()
        )

        print(
            f"⏱️  Processing {len(timestamps)} active time steps out of {len(all_timestamps)} in window (every {time_step_sec}s)..."
        )

        new_records = []
        new_queried_ts: set[int] = set()
        states_url = f"{self.BASE_URL}/states/all"

        cache_hits = 0
        cache_misses = 0
        successful_api = 0
        failed_api = 0
        failure_reasons = {}
        credits_remaining = None

        for ts in tqdm(timestamps, desc="Fetching /states/all"):
            ts_aligned = ts - (ts % 5)

            if use_cache and ts_aligned in queried_ts:
                cache_hits += 1
                continue

            cache_misses += 1
            params = {
                "time": ts_aligned,
                "lamin": round(lat_min - margin, 4),
                "lamax": round(lat_max + margin, 4),
                "lomin": round(lon_min - margin, 4),
                "lomax": round(lon_max + margin, 4),
            }

            try:
                headers = self.token_manager.headers()
                r = self.session.get(
                    states_url, params=params, headers=headers, timeout=12
                )
                if "X-Rate-Limit-Remaining" in r.headers:
                    credits_remaining = r.headers.get("X-Rate-Limit-Remaining")

                if r.status_code == 200:
                    successful_api += 1
                    states = r.json().get("states", []) or []
                    for s in states:
                        if s[6] is not None and s[5] is not None:
                            alt = (
                                float(s[7])
                                if s[7] is not None
                                else (float(s[13]) if s[13] is not None else 0.0)
                            )
                            cat = int(s[17]) if len(s) > 17 and s[17] is not None else 0
                            new_records.append(
                                {
                                    "icao24": s[0],
                                    "callsign": (s[1] or "N/A").strip(),
                                    "timestamp": ts_aligned,
                                    "latitude": float(s[6]),
                                    "longitude": float(s[5]),
                                    "altitude": alt,
                                    "velocity": float(s[9])
                                    if s[9] is not None
                                    else 0.0,
                                    "track": float(s[10]) if s[10] is not None else 0.0,
                                    "vertical_rate": float(s[11])
                                    if s[11] is not None
                                    else 0.0,
                                    "on_ground": bool(s[8]),
                                    "category": cat,
                                }
                            )
                    queried_ts.add(ts_aligned)
                    new_queried_ts.add(ts_aligned)
                elif r.status_code in [400, 403]:
                    failed_api += 1
                    reason = f"HTTP {r.status_code} (State vectors unavailable for time > 1h old)"
                    failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
                elif r.status_code == 429:
                    failed_api += 1
                    reason = "HTTP 429 (Rate Limit / Quota Exceeded)"
                    failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
                    time.sleep(2)
                elif r.status_code >= 500:
                    failed_api += 1
                    reason = f"HTTP {r.status_code} (OpenSky Server Error)"
                    failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
                else:
                    failed_api += 1
                    reason = f"HTTP {r.status_code} ({r.text[:60]})"
                    failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            except requests.RequestException as e:
                failed_api += 1
                reason = f"Network/Connection Error ({type(e).__name__})"
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

            time.sleep(0.04)

        if (new_records or successful_api > 0) and use_cache:
            self.cache.upsert_day_partitions(
                lat_min, lat_max, lon_min, lon_max, new_records, new_queried_ts
            )

        if use_cache:
            df_res = self.cache.read_window(
                lat_min, lat_max, lon_min, lon_max, start_ts, end_ts, margin
            )
            total_store_rows, total_store_aircraft, all_queried_ts = (
                self.cache.get_store_summary(lat_min, lat_max, lon_min, lon_max)
            )
        else:
            df_new = (
                _normalize_dataframe(pd.DataFrame(new_records))
                if new_records
                else pd.DataFrame()
            )
            if not df_new.empty:
                df_res = df_new[
                    (df_new["timestamp"] >= start_ts - 5)
                    & (df_new["timestamp"] <= end_ts + 5)
                    & (df_new["latitude"] >= lat_min - margin)
                    & (df_new["latitude"] <= lat_max + margin)
                    & (df_new["longitude"] >= lon_min - margin)
                    & (df_new["longitude"] <= lon_max + margin)
                ].drop_duplicates(subset=DEDUP_SUBSET)
            else:
                df_res = pd.DataFrame()
            total_store_rows = len(df_res)
            total_store_aircraft = (
                int(df_res["icao24"].nunique()) if not df_res.empty else 0
            )
            all_queried_ts = queried_ts

        total_steps = len(timestamps)
        hit_pct = (cache_hits / total_steps * 100) if total_steps > 0 else 0
        miss_pct = (cache_misses / total_steps * 100) if total_steps > 0 else 0

        print()
        print("=" * 60)
        print("📈 INGESTION & CACHE PERFORMANCE METRICS")
        print("=" * 60)
        print(f"  • Bbox Cache File            : {os.path.basename(cache_path)}")
        print(f"  • Total Time Steps Processed : {total_steps}")
        print(
            f"  • Cache Hits (Found in File) : {cache_hits} ({hit_pct:.1f}% of steps)"
        )
        print(
            f"  • Cache Misses (API Calls)   : {cache_misses} ({miss_pct:.1f}% of steps)"
        )
        print(f"    - Successful (HTTP 200)    : {successful_api} (saved to cache)")
        if failed_api > 0:
            print(f"    - Failed Calls (NOT Cached): {failed_api}")
            print("\n  ⚠️ Failure Breakdown by Reason:")
            for reason, count in failure_reasons.items():
                print(f"    • {reason}: {count} time steps")
        print(f"\n  • OpenSky API Credits Spent  : {cache_misses} credits")
        if credits_remaining is not None:
            print(f"  • Daily API Credits Left     : {credits_remaining}")
        print(
            f"  • Total Records in BBox Cache: {total_store_rows:,} rows ({len(all_queried_ts)} successful time slices)"
        )
        print(f"  • Valid Points for Window    : {len(df_res):,}")
        print(
            f"  • Unique Aircraft in Window  : {df_res['icao24'].nunique() if not df_res.empty else 0:,}"
        )
        print("=" * 60)

        # ----------------------------------------------------------------------
        # Final Report: All Available Time Ranges in the Cache Store
        # ----------------------------------------------------------------------
        timestamps_sorted = sorted(all_queried_ts) if all_queried_ts else []

        segments = []
        if timestamps_sorted:
            cur_start = timestamps_sorted[0]
            cur_end = timestamps_sorted[0]
            cur_count = 1
            gap_threshold_sec = max(300, time_step_sec * 4)  # Detect gaps > 5 mins

            for i in range(1, len(timestamps_sorted)):
                if timestamps_sorted[i] - timestamps_sorted[i - 1] > gap_threshold_sec:
                    segments.append((cur_start, cur_end, cur_count))
                    cur_start = timestamps_sorted[i]
                    cur_end = timestamps_sorted[i]
                    cur_count = 1
                else:
                    cur_end = timestamps_sorted[i]
                    cur_count += 1
            segments.append((cur_start, cur_end, cur_count))

        print()
        print("=" * 60)
        print("📅 COMPLETE CACHE STORE TIME RANGE COVERAGE")
        print("=" * 60)
        print(f"  • Bbox Cache File            : {os.path.basename(cache_path)}")
        print(f"  • Total Stored Records       : {total_store_rows:,} waypoints")
        print(f"  • Total Aircraft Recorded    : {total_store_aircraft:,}")
        print(f"  • Distinct Time Segments     : {len(segments)} segment(s)")
        print()
        if segments:
            print("  🕒 Stored Time Windows in Cache:")
            for idx, (s_ts, e_ts, count) in enumerate(segments, 1):
                dt_s = datetime.fromtimestamp(s_ts, tz=UTC).strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )
                dt_e = datetime.fromtimestamp(e_ts, tz=UTC).strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )
                span_min = max(0.1, (e_ts - s_ts) / 60.0)
                span_hrs = span_min / 60.0
                span_str = (
                    f"{span_hrs:.2f} hrs" if span_hrs >= 1.0 else f"{span_min:.1f} mins"
                )
                print(f"    [{idx}] {dt_s} -> {dt_e} ({span_str}, {count} time slices)")
        else:
            print("  (Cache currently empty)")
        print("=" * 60)
        print()

        return df_res


def main():
    parser = argparse.ArgumentParser(
        description="Fetch and cache OpenSky flight state vectors."
    )
    parser.add_argument(
        "--lat-min",
        type=float,
        default=47.1102,
        help="Minimum latitude (default: 47.1102)",
    )
    parser.add_argument(
        "--lat-max",
        type=float,
        default=47.4855,
        help="Maximum latitude (default: 47.4855)",
    )
    parser.add_argument(
        "--lon-min",
        type=float,
        default=8.3720,
        help="Minimum longitude (default: 8.3720)",
    )
    parser.add_argument(
        "--lon-max",
        type=float,
        default=9.0478,
        help="Maximum longitude (default: 9.0478)",
    )
    parser.add_argument(
        "--lookback-min",
        type=int,
        default=50,
        help="Lookback minutes from now (default: 50)",
    )
    parser.add_argument(
        "--step-sec",
        type=int,
        default=20,
        help="Sampling step resolution in seconds (default: 20)",
    )
    parser.add_argument(
        "--active-start-hour",
        type=int,
        default=5,
        help="Earliest operating hour (0-23, default: 5 for 5 AM)",
    )
    parser.add_argument(
        "--active-end-hour",
        type=int,
        default=23,
        help="Latest operating hour (0-23, default: 23 for 11 PM)",
    )
    parser.add_argument(
        "--use-local-tz",
        action="store_true",
        default=True,
        help="Use local timezone for operating hours (default: True)",
    )
    parser.add_argument(
        "--use-utc",
        dest="use_local_tz",
        action="store_false",
        help="Use UTC timezone for operating hours",
    )
    parser.add_argument(
        "--cache-dir", type=str, default=DEFAULT_CACHE_DIR, help="Cache directory"
    )
    parser.add_argument(
        "--credentials",
        type=str,
        default=DEFAULT_CREDS_FILE,
        help="Path to credentials.json",
    )
    parser.add_argument(
        "--client-id",
        type=str,
        default=os.environ.get("OPENSKY_CLIENT_ID", ""),
        help="OpenSky OAuth2 Client ID (or via OPENSKY_CLIENT_ID env var)",
    )
    parser.add_argument(
        "--client-secret",
        type=str,
        default=os.environ.get("OPENSKY_CLIENT_SECRET", ""),
        help="OpenSky OAuth2 Client Secret (or via OPENSKY_CLIENT_SECRET env var)",
    )

    args = parser.parse_args()

    _now = datetime.now(UTC)
    # Floor to clean minute boundaries
    start_dt = (_now - timedelta(minutes=args.lookback_min)).replace(
        second=0, microsecond=0
    )
    end_dt = (_now - timedelta(minutes=2)).replace(second=0, microsecond=0)

    start_ts = int(start_dt.timestamp())
    end_ts = int(end_dt.timestamp())

    fetcher = OpenSkyStatesFetcher(
        client_id=args.client_id,
        client_secret=args.client_secret,
        cache_dir=args.cache_dir,
        credentials_file=args.credentials,
    )

    fetcher.fetch_states(
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
        start_ts=start_ts,
        end_ts=end_ts,
        time_step_sec=args.step_sec,
        use_cache=True,
        active_start_hour=args.active_start_hour,
        active_end_hour=args.active_end_hour,
        use_local_tz=args.use_local_tz,
    )


if __name__ == "__main__":
    main()
