"""Validate and load frozen artifacts without deserializing models."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


class DataError(ValueError):
    """An artifact error suitable for display in the local dashboard."""


def project_path(relative):
    path = Path(relative)
    if path.is_absolute() or path.drive or ".." in path.parts:
        raise DataError(f"프로젝트 상대경로만 사용할 수 있습니다 · {relative}")
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise DataError(f"프로젝트 밖의 파일은 읽을 수 없습니다 · {relative}")
    if not resolved.is_file():
        raise DataError(f"저장 파일을 찾을 수 없습니다 · {relative}")
    return resolved


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


@st.cache_data(show_spinner=False, max_entries=32)
def _json(relative, stamp):
    return json.loads(project_path(relative).read_text(encoding="utf-8-sig"))


def load_json(relative):
    path = project_path(relative)
    if path.suffix.lower() != ".json":
        raise DataError(f"JSON 파일이 필요합니다 · {relative}")
    try:
        result = _json(relative, _stamp(path))
    except (OSError, ValueError) as error:
        raise DataError(f"JSON을 읽을 수 없습니다 · {relative}") from error
    if not isinstance(result, dict):
        raise DataError(f"JSON 최상위 값은 객체여야 합니다 · {relative}")
    return result


@st.cache_data(show_spinner=False, max_entries=48)
def _table(relative, stamp, columns, required, date_columns, numeric_columns, date_filter, start, end, equals):
    path = project_path(relative)
    if path.suffix == ".parquet":
        available = pq.ParquetFile(path).schema_arrow.names
    else:
        available = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    requested = tuple(dict.fromkeys((*columns, *date_columns, *numeric_columns, *(key for key, _ in equals),
                                    *((date_filter,) if date_filter else ()))))
    missing = sorted((set(required) | set(requested)) - set(available))
    if missing:
        raise DataError(f"필수 컬럼 누락 · {relative} · {', '.join(missing)}")
    selection = list(requested) if columns else None
    if path.suffix == ".parquet":
        filters = [(key, "==", value) for key, value in equals]
        if start is not None:
            filters.append((date_filter, ">=", pd.Timestamp(start)))
        if end is not None:
            filters.append((date_filter, "<=", pd.Timestamp(end)))
        frame = pq.read_table(path, columns=selection, filters=filters or None).to_pandas(ignore_metadata=True)
    else:
        frame = pd.read_csv(path, usecols=selection, encoding="utf-8-sig", float_precision="round_trip",
                            dtype={"ticker": "string"} if "ticker" in available else None)
        for key, value in equals:
            frame = frame.loc[frame[key].eq(value)]
    for col in date_columns:
        frame[col] = pd.to_datetime(frame[col], errors="raise")
    if path.suffix == ".csv" and date_filter:
        if start is not None:
            frame = frame.loc[frame[date_filter].ge(pd.Timestamp(start))]
        if end is not None:
            frame = frame.loc[frame[date_filter].le(pd.Timestamp(end))]
    if "ticker" in frame:
        frame["ticker"] = frame["ticker"].astype("string")
        if not frame["ticker"].str.fullmatch(r"[0-9A-Z]{6}", na=False).all():
            raise DataError(f"6자리 종목코드 형식 오류 · {relative}")
    for col in numeric_columns:
        frame[col] = pd.to_numeric(frame[col], errors="raise").replace([np.inf, -np.inf], np.nan)
    return frame.loc[:, list(columns)] if columns else frame


def load_table(relative, *, columns=(), required=(), dates=(), numeric=(), date_filter=None, start=None, end=None, equals=()):
    path = project_path(relative)
    if path.suffix not in {".csv", ".parquet"}:
        raise DataError(f"CSV 또는 Parquet 파일이 필요합니다 · {relative}")
    if (start is not None or end is not None) and not date_filter:
        raise DataError("기간을 제한하려면 날짜 컬럼이 필요합니다.")
    date_columns = tuple(dict.fromkeys((*dates, *((date_filter,) if date_filter else ()))))
    try:
        if start is not None and end is not None and pd.Timestamp(start) > pd.Timestamp(end):
            raise DataError("조회 시작일은 종료일 이하여야 합니다.")
        return _table(relative, _stamp(path), tuple(columns), tuple(required), date_columns, tuple(numeric),
                      date_filter, start, end, tuple(equals))
    except DataError:
        raise
    except (OSError, TypeError, ValueError) as error:
        raise DataError(f"저장 테이블의 날짜, 숫자 또는 파일 형식 오류 · {relative}") from error


def catalog_table(catalog, key, **kwargs):
    try:
        entry = catalog[key]
    except KeyError as error:
        raise DataError(f"데이터 카탈로그에 등록되지 않은 항목입니다 · {key}") from error
    return load_table(entry["path"], required=entry["required_columns"], **kwargs)


def require_cutoff(frame, column, cutoff, *, exact=True):
    dates = pd.to_datetime(frame[column], errors="raise").dropna()
    limit = pd.Timestamp(cutoff)
    if dates.empty or dates.max() > limit or (exact and dates.max() != limit):
        raise DataError(f"저장 데이터의 마지막 관측일 불일치 · 기준 {cutoff}")


def load_npy(relative):
    """Return an on-demand read-only memmap. Avoid materializing it in Streamlit's cache."""
    path = project_path(relative)
    if path.suffix != ".npy":
        raise DataError(f"NPY 파일이 필요합니다 · {relative}")
    try:
        return np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        raise DataError(f"NPY 배열을 읽을 수 없습니다 · {relative}") from error


@st.cache_data(show_spinner=False, max_entries=8)
def _npz(relative, stamp, keys):
    with np.load(project_path(relative), allow_pickle=False) as archive:
        missing = sorted(set(keys) - set(archive.files))
        if missing:
            raise DataError(f"NPZ 배열 키 누락 · {', '.join(missing)}")
        return {key: archive[key] for key in keys}


def load_npz(relative, *, keys):
    path = project_path(relative)
    if path.suffix != ".npz" or not keys:
        raise DataError(f"NPZ 파일과 읽을 배열 키가 필요합니다 · {relative}")
    try:
        arrays = _npz(relative, _stamp(path), tuple(keys))
    except DataError:
        raise
    except (OSError, ValueError, EOFError) as error:
        raise DataError(f"NPZ 배열을 읽을 수 없습니다 · {relative}") from error
    for array in arrays.values():
        array.setflags(write=False)
    return arrays
