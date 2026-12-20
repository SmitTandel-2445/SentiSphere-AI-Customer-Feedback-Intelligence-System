"""Page 2: Upload Dataset — CSV upload, validation, column mapping, cleaning, and ML scoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.backend_service import (
    clear_active_dataset,
    get_active_quality_summary,
    get_active_reviews_df,
    get_dataset_mode,
    get_dataset_status,
    get_uploaded_meta,
    is_using_sample_fallback,
    process_uploaded_csv,
    restore_cleaned_dataset,
)
from src.data.upload_security import MAX_UPLOAD_MB, MAX_UPLOAD_ROWS, read_uploaded_table_safely
from src.data.validator import infer_column_mapping
from app.components import (
    card_container,
    render_empty_state,
    render_html_block,
    render_icon,
    render_kpi_card,
    render_page_header,
    render_section_header,
    render_styled_table,
)
from app.navigation import render_top_bar


def render_page() -> None:
    """Render the Upload Dataset page."""
    render_top_bar("upload")

    status_label, status_tone = get_dataset_status()
    render_page_header(
        title="Upload Dataset",
        subtitle="Upload a customer reviews CSV file to validate schema, clean text, run ML sentiment predictions, and assign topics.",
        icon_name="upload",
        badges=[(status_label, status_tone, "database"), ("Safe In-Memory Processing", "accent", "file-text")],
    )

    col_upload, col_guide = st.columns([1.45, 1.0])
    uploaded_raw_df = None
    uploaded_file_name = ""
    uploaded_file_size = 0

    with col_upload:
        with card_container("upload_dropzone"):
            upload_svg = render_icon("upload", size=20)
            render_html_block(
                f"""
                <div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.4rem;">
                    <span class="fi-kpi-icon">{upload_svg}</span>
                    <div>
                        <div style="font-weight:600;color:var(--text-primary);font-size:0.98rem;">
                            Drag & Drop Customer Reviews CSV
                        </div>
                        <div style="font-size:0.8rem;color:var(--text-secondary);">
                            Supported: CSV, ZIP, or GZ (.csv / .zip / .gz) • Max {MAX_UPLOAD_MB} MB ({MAX_UPLOAD_ROWS:,} rows max)
                        </div>
                    </div>
                </div>
                """
            )
            uploaded_file = st.file_uploader(
                "Choose a CSV, ZIP, or GZ file",
                type=["csv", "zip", "gz"],
                accept_multiple_files=False,
                label_visibility="collapsed",
                key="csv_dataset_uploader",
            )
            st.caption("During transfer, a spinner appears beside your filename until upload completes. Tip: zipping large CSVs speeds up upload ~5×.")
            if uploaded_file is not None:
                try:
                    uploaded_file_name = uploaded_file.name
                    uploaded_file_size = uploaded_file.size
                    upload_sig = (uploaded_file_name, uploaded_file_size)
                    if st.session_state.get("_raw_upload_sig") != upload_sig:
                        with st.spinner(f"Reading '{uploaded_file_name}' safely into memory..."):
                            parsed_df, was_truncated = read_uploaded_table_safely(
                                uploaded_file,
                                filename=uploaded_file_name,
                                size_bytes=uploaded_file_size,
                                max_rows=MAX_UPLOAD_ROWS,
                            )
                        st.session_state["_raw_upload_sig"] = upload_sig
                        st.session_state["_raw_upload_df"] = parsed_df
                        st.session_state["_raw_upload_truncated"] = was_truncated
                    uploaded_raw_df = st.session_state.get("_raw_upload_df")
                    if st.session_state.get("_raw_upload_truncated"):
                        render_html_block(
                            f'<p style="margin:0.4rem 0 0 0;font-size:0.76rem;color:var(--text-muted);opacity:0.82;line-height:1.4;">'
                            f"System safety cap: loaded the first {MAX_UPLOAD_ROWS:,} rows to keep Cloud memory fast and stable.</p>"
                        )
                except Exception as exc:
                    st.error(f"Upload blocked or failed to parse: {exc}")
            else:
                st.session_state.pop("_raw_upload_sig", None)
                st.session_state.pop("_raw_upload_df", None)
                st.session_state.pop("_raw_upload_truncated", None)

    with col_guide:
        with card_container("upload_guide"):
            info_svg = render_icon("file-text", size=18)
            render_html_block(
                f"""
                <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.55rem;">
                    <span class="fi-kpi-icon">{info_svg}</span>
                    <div style="font-weight:600;color:var(--text-primary);font-size:0.96rem;">
                        Dataset Upload Instructions
                    </div>
                </div>
                <ul style="margin:0;padding-left:1.15rem;color:var(--text-secondary);font-size:0.84rem;line-height:1.65;">
                    <li>Provide a comma-separated <code>.csv</code> file with a header row.</li>
                    <li>At least one review text column is required (e.g., <code>review_text</code>, <code>Summary</code>, <code>Review</code>).</li>
                    <li>Optional columns: <code>product_category</code>, <code>product_name</code>, <code>rating</code>, <code>sentiment</code>, <code>date</code>.</li>
                    <li>Uploaded data is processed in memory and never overwrites the raw training dataset.</li>
                </ul>
                """
            )
            default_btn_label = "Load Sample" if is_using_sample_fallback() else "Load Cleaned"
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button(default_btn_label, key="upload_use_cleaned", icon=":material/restart_alt:", width="stretch"):
                    restore_cleaned_dataset()
                    st.rerun()
            with btn_col2:
                if st.button("Clear Dataset", key="upload_clear_data", icon=":material/delete_outline:", width="stretch"):
                    st.session_state.pop("_raw_upload_sig", None)
                    st.session_state.pop("_raw_upload_df", None)
                    st.session_state.pop("_raw_upload_truncated", None)
                    clear_active_dataset()
                    st.rerun()

    flash = st.session_state.pop("_upload_flash", None)
    if flash:
        st.success(flash["success"])
        for warn in flash.get("warnings", []):
            st.warning(warn)

    # Column mapping & validation workflow when a CSV is selected in uploader
    if uploaded_raw_df is not None:
        render_section_header(
            "Column Mapping & Validation",
            subtitle=f"File '{uploaded_file_name}' ({len(uploaded_raw_df):,} rows × {len(uploaded_raw_df.columns)} columns) ready for validation.",
            icon_name="settings",
        )
        detected = infer_column_mapping(uploaded_raw_df)
        det_text = detected.get("review_text") or detected.get("review_summary") or detected.get("review_title") or "Not auto-detected"
        det_cat = detected.get("product_category") or detected.get("product_name") or "Optional / None"
        st.caption(
            f"Auto-detected columns — Text: `{det_text}` · Category/Product: `{det_cat}` · "
            f"Rating: `{detected.get('rating') or 'None'}` · Sentiment: `{detected.get('sentiment') or 'Predicted by ML'}`"
        )
        raw_cols = ["(Auto-detect)"] + [str(c) for c in uploaded_raw_df.columns]
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            map_text = st.selectbox("Review Text Column", raw_cols, key="map_review_text")
        with m2:
            map_cat = st.selectbox("Category / Product Column", raw_cols, key="map_category")
        with m3:
            map_rate = st.selectbox("Rating Column", raw_cols, key="map_rating")
        with m4:
            map_sent = st.selectbox("Sentiment Column (Optional)", raw_cols, key="map_sentiment")

        overrides = {
            "review_text": None if map_text == "(Auto-detect)" else map_text,
            "product_category": None if map_cat == "(Auto-detect)" else map_cat,
            "rating": None if map_rate == "(Auto-detect)" else map_rate,
            "sentiment": None if map_sent == "(Auto-detect)" else map_sent,
        }

        max_rows_limit = None
        if len(uploaded_raw_df) > 25000:
            fast_sample = st.checkbox(
                f"Fast Mode: analyze 25,000-row representative sample (recommended for {len(uploaded_raw_df):,} rows on Streamlit Cloud)",
                value=True,
                key="upload_fast_sample_toggle",
            )
            if fast_sample:
                max_rows_limit = 25000

        if st.button(
            "Validate, Clean & Run AI Analysis",
            key="process_uploaded_btn",
            icon=":material/play_arrow:",
            type="primary",
        ):
            progress_bar = st.progress(0, text="Starting dataset processing... (0%)")

            def _update_progress(pct: int, text: str) -> None:
                progress_bar.progress(min(max(int(pct), 0), 100), text=text)

            ok, val_res, _ = process_uploaded_csv(
                uploaded_raw_df,
                filename=uploaded_file_name,
                size_bytes=uploaded_file_size,
                column_overrides=overrides,
                max_rows=max_rows_limit,
                progress_callback=_update_progress,
            )
            if not ok:
                progress_bar.empty()
                for err in val_res.errors:
                    st.error(err)
            else:
                _update_progress(100, f"Completed! '{uploaded_file_name}' ready (100%)")
                st.session_state.pop("_raw_upload_df", None)
                st.session_state.pop("_raw_upload_sig", None)
                st.session_state["_upload_flash"] = {
                    "success": f"Processed '{uploaded_file_name}' successfully! All dashboard pages now reflect your uploaded CSV.",
                    "warnings": list(val_res.warnings),
                }
                st.rerun()

    active_df = get_active_reviews_df()
    mode = get_dataset_mode()

    if active_df is None or active_df.empty:
        render_empty_state(
            "No Dataset Active",
            "Upload a CSV file above or click 'Use Cleaned Dataset' to inspect records, schema, and quality metrics.",
            icon_name="upload",
        )
        return

    meta = get_uploaded_meta() if mode == "uploaded" else None
    file_name = meta["filename"] if meta else "cleaned_reviews.csv"
    file_size = f"{meta['size_kb']} KB" if meta else "Cleaned Dataset"

    render_section_header(
        "Active Dataset Information",
        subtitle="Metadata and record counts for the active workspace dataset.",
        icon_name="file-text",
        badge_text="Uploaded & Scored CSV" if mode == "uploaded" else "Flipkart Cleaned Dataset",
        badge_tone="positive" if mode == "uploaded" else "accent",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Active File", file_name, delta_text="CSV source", icon_name="file-text", tone="accent")
    with k2:
        render_kpi_card("Total Rows", f"{len(active_df):,}", delta_text="Cleaned records", icon_name="database", tone="accent")
    with k3:
        render_kpi_card("Total Columns", len(active_df.columns), delta_text="Available fields", icon_name="layers", tone="accent")
    with k4:
        render_kpi_card("Source Mode", file_size, delta_text="In-memory" if mode == "uploaded" else "Processed CSV", icon_name="upload", tone="positive" if mode == "uploaded" else "neutral")

    if meta and meta.get("cleaning_summary"):
        cs = meta["cleaning_summary"]
        removed = cs.get("records_removed_total", 0)
        dups = cs.get("breakdown_removed", {}).get("duplicate_rows", 0)
        st.info(
            f"Upload cleaning summary: {cs.get('original_record_count', 0):,} raw rows → "
            f"{cs.get('final_record_count', 0):,} clean rows ({removed:,} removed, including {dups:,} duplicates)."
        )

    render_section_header(
        "Dataset Preview",
        subtitle="First 15 records from the active dataset.",
        icon_name="search",
    )
    preview_cols = [
        c for c in ["review_text", "sentiment", "predicted_sentiment", "confidence", "topic", "product_category", "product_name", "rating"]
        if c in active_df.columns
    ]
    display_preview = active_df[preview_cols] if preview_cols else active_df
    render_styled_table(display_preview, max_rows=15, badge_columns=("sentiment", "predicted_sentiment"))

    quality = get_active_quality_summary() or {}
    c_cols, c_qual = st.columns([1.2, 1.0])
    with c_cols:
        render_section_header(
            "Column Schema & Missing Values",
            subtitle="Field types, non-null counts, and missing counts.",
            icon_name="tags",
        )
        schema_df = quality.get("schema_df", pd.DataFrame())
        render_styled_table(schema_df, max_rows=50, badge_columns=())

    with c_qual:
        render_section_header(
            "Data Quality Summary",
            subtitle="Integrity checks on the active dataset.",
            icon_name="check-circle",
            badge_text="Verified",
            badge_tone="positive",
        )
        total_missing = quality.get("total_missing", 0)
        duplicate_rows = quality.get("duplicate_rows", 0)
        has_cleaned = "cleaned_text" in active_df.columns
        has_sentiment = "sentiment" in active_df.columns

        with card_container("upload_quality"):
            render_html_block(
                f"""
                <div style="display:flex;flex-direction:column;gap:0.65rem;font-size:0.86rem;color:var(--text-secondary);">
                    <div style="display:flex;justify-content:space-between;border-bottom:1px solid var(--border);padding-bottom:0.45rem;">
                        <span>Missing Cell Values</span>
                        <strong style="color:var(--text-primary);">{total_missing:,}</strong>
                    </div>
                    <div style="display:flex;justify-content:space-between;border-bottom:1px solid var(--border);padding-bottom:0.45rem;">
                        <span>Exact Duplicate Rows</span>
                        <strong style="color:var(--text-primary);">{duplicate_rows:,}</strong>
                    </div>
                    <div style="display:flex;justify-content:space-between;border-bottom:1px solid var(--border);padding-bottom:0.45rem;">
                        <span>NLP Cleaned Text Ready</span>
                        <strong style="color:var(--positive);">{'Yes' if has_cleaned else 'No'}</strong>
                    </div>
                    <div style="display:flex;justify-content:space-between;">
                        <span>Sentiment Labels Available</span>
                        <strong style="color:var(--positive);">{'Yes' if has_sentiment else 'Pending'}</strong>
                    </div>
                </div>
                """
            )


render_page()
