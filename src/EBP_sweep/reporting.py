"""PDF data-validation summaries for a completed target."""

import csv
import os

import numpy as np
from astroquery.mast import Catalogs
from fpdf import FPDF
from PIL import Image

from . import config
from .utils import format_ranges


def get_target_coordinates(tic_id):
    """Look up the exact TIC ID in MAST, or return N/A for both coordinates."""
    try:
        tic_number = int(str(tic_id).strip().upper().removeprefix("TIC").strip())
        catalog_data = Catalogs.query_criteria(catalog="TIC", ID=tic_number)
        for row in catalog_data:
            if int(row["ID"]) != tic_number:
                continue
            if np.ma.is_masked(row["ra"]) or np.ma.is_masked(row["dec"]):
                raise ValueError("TIC coordinates are masked.")
            ra, dec = float(row["ra"]), float(row["dec"])
            if not (np.isfinite(ra) and np.isfinite(dec)
                    and 0 <= ra < 360 and -90 <= dec <= 90):
                raise ValueError("TIC coordinates are invalid.")
            return ra, dec
        raise ValueError("No matching TIC catalog entry found.")
    except Exception as exc:
        print(f"[WARNING] {tic_id}: MAST coordinate lookup failed: {exc}. "
              "Using N/A for RA and Dec.")
        return "N/A", "N/A"


def _image_dimensions(path, max_width, max_height):
    """Fit an image inside a bounding box without changing its aspect ratio."""
    with Image.open(path) as image:
        width, height = image.size
    scale = min(max_width / width, max_height / height)
    return width * scale, height * scale


def make_pdf(tic_id, P_primary, primP_err, P_secondary, secP_err, flat_lc, primary_method, secondary_method, primary_scatter, secondary_scatter):
    """
    Generate a PDF summary for a given TIC ID with primary and secondary period information.

    Parameters
    -----------
    tic_id: str
        The TIC ID of the target.
    P_primary: float
        The primary period of the binary system.
    primP_err: float
        The error in the primary period.
    P_secondary: float
        The secondary period of the binary system.
    secP_err: float
        The error in the secondary period.
    flat_lc: LightCurve
        The flattened TESS light curve object.
    primary_method: str
        The method used to determine the primary T0.
    secondary_method: str
        The method used to determine the secondary T0.
    primary_scatter: float
        The scatter in the primary eclipse timing.
    secondary_scatter: float
        The scatter in the secondary eclipse timing.

    Returns
    -------
    None
    """
    ra, dec = get_target_coordinates(tic_id)

    P_avg = (P_primary + P_secondary) / 2
    per_diff = round(((abs(P_primary - P_secondary) / P_avg)) * 100, 7)

    sectors = np.unique(np.asarray(getattr(flat_lc.sector, "value", flat_lc.sector)))
    text_lines = [
        f"Primary Period: {round(P_primary, 7)} days",
        f"Secondary Period: {round(P_secondary, 7)} days",
        f"Period Percent Difference: {per_diff:.2e}%",
        f"Number of Sectors: {len(sectors)}",
        f"Sectors: {format_ranges(sectors) if len(sectors) else 'N/A'}",
        f"RA: {ra}",
        f"Dec: {dec}",
        f"Primary T0 Method: {primary_method}",
        f"Secondary T0 Method: {secondary_method}",
        f"Primary Scatter: {round(primary_scatter, 10)} min",
        f"Secondary Scatter: {round(secondary_scatter, 10)} min"
    ]
    block_text = "\n".join(text_lines)

    # Keep the O-C diagram and summary in separate columns, with a fixed gap.
    # All dimensions are in mm on an A4 portrait page.
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    margin, gap = 8, 6
    pdf.set_margins(margin, margin, margin)
    pdf.set_auto_page_break(auto=True, margin=margin)
    pdf.add_page()
    pdf.set_font("Times", "", 16)
    pdf.cell(w=0, h=10, text=str(tic_id), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    content_width = pdf.w - pdf.l_margin - pdf.r_margin
    page_bottom = pdf.h - pdf.b_margin
    top_y = pdf.get_y()
    summary_width = 67
    oc_width = content_width - summary_width - gap
    summary_x = pdf.l_margin + oc_width + gap

    oc_plot = os.path.join(config.fig_path(config.FIG_OC_DIR), f'TIC{tic_id[4:]}_OCwErr.png')
    oc_w, oc_h = _image_dimensions(oc_plot, oc_width, page_bottom - top_y)
    pdf.image(oc_plot, x=pdf.l_margin + (oc_width - oc_w) / 2,
              y=top_y, w=oc_w, h=oc_h)

    # Let FPDF wrap long sector lists and other values. Its cursor after the
    # multi_cell gives the actual bottom of the summary, including wrapped lines.
    first_page = pdf.page_no()
    pdf.set_font("Times", "", 10)
    pdf.set_xy(summary_x, top_y)
    pdf.multi_cell(w=summary_width, h=6.5, text=block_text, border=1,
                   align="L", new_x="LMARGIN", new_y="NEXT")
    if pdf.page_no() == first_page:
        lower_y = max(top_y + oc_h, pdf.get_y()) + gap
    else:
        # A very long summary may continue on another page; use its last page.
        lower_y = pdf.get_y() + gap

    # Place the four-panel plot below BOTH upper elements. Prefer its full
    # available width; if it cannot fit, start a new page rather than overlap
    # or squeeze it into a small space. Tall images fit the new page as well.
    panel_plot = os.path.join(config.fig_path(config.FIG_4PANEL_DIR), f'TIC{tic_id[4:]}_4panel_new.png')
    panel_w, panel_h = _image_dimensions(panel_plot, content_width, page_bottom - pdf.t_margin)
    if lower_y + panel_h > page_bottom:
        pdf.add_page()
        lower_y = pdf.get_y()
    pdf.image(panel_plot, x=pdf.l_margin + (content_width - panel_w) / 2,
              y=lower_y, w=panel_w, h=panel_h)

    # Write the report before appending its period record. A failed PDF write
    # therefore cannot create a new CSV row for a report that was not saved.
    out_dir = config.fig_path(config.FIG_DVSUMMARY_DIR)
    os.makedirs(out_dir, exist_ok=True)
    pdf.output(os.path.join(out_dir, f'TIC{tic_id[4:]}_dv_wErr.pdf'))

    os.makedirs(config.data_path(), exist_ok=True)
    with open(config.data_path(config.GOOD_PERIODS_LOG), 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([tic_id, P_primary, primP_err, P_secondary, secP_err, per_diff])


def create_DV_summary_pdf(tic_id,
                           P_pri_new, primP_err,
                           P_sec_new, secP_err,
                           flat_lc,
                           primary_method, secondary_method,
                           pri_std, sec_std):
    """Create a summary PDF for the target with all relevant plots and information."""
    # Coordinate lookup is already best-effort. Do not retry the whole PDF
    # (and potentially repeat a MAST request or CSV write) for local errors.
    try:
        make_pdf(tic_id, P_pri_new, primP_err, P_sec_new, secP_err,
                 flat_lc, primary_method, secondary_method, pri_std, sec_std)
        print(f"create_DV_summary_pdf: Successfully created PDF for {tic_id}")
    except Exception as exc:
        print(f"create_DV_summary_pdf: Failed to create PDF for {tic_id}: {exc}")
