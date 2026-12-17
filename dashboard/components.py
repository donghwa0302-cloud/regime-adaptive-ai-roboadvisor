"""Consistent headings, formatting, and status components."""
import logging
from html import escape
from math import isfinite

import streamlit as st

from .theme import COLORS


def _format(value, pattern, *, factor=1):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return pattern.format(number * factor) if isfinite(number) else "N/A"


def percent(value, digits=2):
    return _format(value, f"{{:.{digits}f}}%", factor=100)


def percentage_points(value, digits=2):
    return _format(value, f"{{:+.{digits}f}}%p", factor=100)


def krw(value):
    return _format(value, "₩{:,.0f}")


def number(value, digits=0):
    return _format(value, f"{{:,.{digits}f}}")


def page_title(title, description, cutoff):
    st.markdown(f'<div class="reg-header"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="reg-context"><span>데이터 기준일 <b>{escape(cutoff)}</b></span>'
                '<span>저장 데이터 · 실시간 시세 아님</span></div>', unsafe_allow_html=True)


def kpi(label, value, detail, *, tone="text"):
    st.markdown(
        f'<div class="reg-card"><div class="reg-label">{escape(label)}</div>'
        f'<div class="reg-value" style="color:{COLORS[tone]}">{escape(value)}</div>'
        f'<div class="reg-detail">{escape(detail)}</div></div>', unsafe_allow_html=True,
    )


def source(*paths):
    st.markdown(f'<div class="reg-source">데이터 출처 · {escape(" · ".join(paths))}</div>',
                unsafe_allow_html=True)


def methodology(message):
    st.caption(message)


def show_error(error):
    logging.getLogger(__name__).warning("Dashboard data error: %s", error)
    st.error("저장 데이터를 표시할 수 없습니다. 자료의 경로와 스키마를 운영 환경에서 확인해 주세요.")


def data_notice(message, error, *, informational=False):
    logging.getLogger(__name__).warning("%s: %s", message, error)
    (st.info if informational else st.warning)(message)


def warning(message):
    st.warning(message)


def pending(message):
    st.info(message)


def data_table(frame, **kwargs):
    st.dataframe(frame.astype(object).where(frame.notna(), "N/A"), hide_index=True, **kwargs)


def connected(settings, key, *, columns, dates=(), date_filter=None, start=None, end=None):
    from .data_loader import DataError, catalog_table

    frame = catalog_table(settings["catalog"], key, columns=columns, dates=dates,
                          date_filter=date_filter, start=start, end=end)
    if frame.empty:
        raise DataError(f"조회 기간에 저장된 관측값이 없습니다 · {key}")
    st.success("저장 데이터 연결 확인")
    source(settings["catalog"][key]["path"])
    pending("상세 분석 준비 중")
