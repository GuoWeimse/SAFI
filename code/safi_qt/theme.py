"""Design tokens and the generated Qt stylesheet for the SAFI desktop panel.

One token table per mode; the stylesheet is generated from it, so every colour
is defined exactly once. Nothing here reads or writes analysis settings.
"""
from __future__ import annotations

# The colours of the second review's table 5.1, confirmed with the design of
# 2026-12-18 (D-065): main background, panels, the image canvas (always
# dark), main action, selection, text, secondary text, warning; error and
# divider were added in the design. The other tokens are steps between them.
LIGHT = {
    "name": "light",
    "bg": "#f5f7fa",
    "surface": "#ffffff",
    "surface_2": "#f0f3f7",
    "surface_3": "#e6eaf0",
    "border": "#dde3ea",
    "border_strong": "#c6ced9",
    "text": "#172033",
    "text_dim": "#546579",
    "text_faint": "#8592a3",
    # hints, notes and units: 4.5:1 on the panel surfaces, still a step below
    # text_dim. text_faint stays for disabled controls, which should recede
    "text_hint": "#5f6f82",
    "accent": "#246bfd",
    "accent_hover": "#1857d9",
    "accent_soft": "#e8f0ff",
    "accent_border": "#b3ccff",
    "ok": "#12805c",
    "ok_soft": "#e6f5ef",
    "warn": "#a65d00",
    "warn_soft": "#fff4e0",
    "err": "#c23a3a",
    "err_soft": "#fdecec",
    "rail": "#eef1f5",
    "console_bg": "#101317",
    "console_text": "#ced5e0",
    "canvas": "#101317",
    "select": "#008c95",
    "select_soft": "#e0f4f5",
}

DARK = {
    "name": "dark",
    "bg": "#171b22",
    "surface": "#202630",
    "surface_2": "#262d39",
    "surface_3": "#2e3643",
    "border": "#303845",
    "border_strong": "#424c5c",
    "text": "#e6ebf2",
    "text_dim": "#a5b2c3",
    "text_faint": "#75839a",
    "text_hint": "#8d9bb0",
    "accent": "#5794ff",
    "accent_hover": "#75a8ff",
    "accent_soft": "#1b2a45",
    "accent_border": "#33507f",
    "ok": "#3fb984",
    "ok_soft": "#14291f",
    "warn": "#ffc15a",
    "warn_soft": "#2e2614",
    "err": "#ff8a80",
    "err_soft": "#33191a",
    "rail": "#1a1f27",
    "console_bg": "#0b0e12",
    "console_text": "#ced5e0",
    "canvas": "#0b0e12",
    "select": "#35d4c5",
    "select_soft": "#12302f",
}

# Windows ships Segoe UI Variable on 11 and Segoe UI on 10; YaHei UI carries the
# CJK glyphs in both cases. Qt falls through the list per glyph.
FONT_UI = '"Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI"'
FONT_MONO = '"Cascadia Mono", "Consolas", monospace'

# Point sizes. The panel is a dense parameter form, not a document: at
# 12pt body every field box carried more height than its digits needed
# and the pages ran past the narrowest viewport. These are still above
# the 9pt Windows UI default, which CJK glyphs need to stay legible.
SIZE = {"display": 16, "title": 12, "body": 10, "small": 9, "micro": 8}
# 4 px rhythm: every margin and gap in the app is a multiple of these
SPACE = {"xs": 4, "sm": 8, "md": 12, "lg": 16, "xl": 24, "xxl": 32}
RADIUS = {"sm": 4, "md": 6, "lg": 9, "pill": 999}


def tokens(mode: str = "light") -> dict:
    return dict(DARK if mode == "dark" else LIGHT)


def stylesheet(mode: str = "light") -> str:
    values = tokens(mode)
    values.update({f"s_{k}": v for k, v in SPACE.items()})
    values.update({f"r_{k}": v for k, v in RADIUS.items()})
    values.update({f"f_{k}": v for k, v in SIZE.items()})
    values["font_ui"] = FONT_UI
    values["font_mono"] = FONT_MONO
    return _QSS.format(**values)


_QSS = """
/* ---------------------------------------------------------------- base */
QWidget {{
    background: transparent;
    color: {text};
    font-family: {font_ui};
    font-size: {f_body}pt;
}}
#Root, QMainWindow {{ background: {bg}; }}
QToolTip {{
    background: {surface};
    color: {text};
    border: 1px solid {border_strong};
    border-radius: {r_sm}px;
    padding: 6px 8px;
}}

/* ---------------------------------------------------------------- rail */
#Rail {{ background: {rail}; border-right: 1px solid {border}; }}
#RailBrand {{
    font-size: {f_display}pt;
    font-weight: 600;
    color: {text};
    letter-spacing: 1px;
}}
#RailBrandSub {{ font-size: {f_micro}pt; color: {text_faint}; letter-spacing: 1px; }}
#RailFoot {{ font-size: {f_micro}pt; color: {text_faint}; }}
#RailGroup {{
    font-size: {f_micro}pt;
    color: {text_faint};
    font-weight: 600;
    letter-spacing: 1px;
}}
QPushButton#RailItem {{
    background: transparent;
    border: none;
    border-radius: {r_md}px;
    color: {text_dim};
    text-align: left;
    padding: 8px 10px 8px 12px;
    font-size: {f_body}pt;
}}
QPushButton#RailItem:hover {{ background: {surface_2}; color: {text}; }}
QPushButton#RailWorkbench {{
    background: {accent_soft};
    border: 1px solid {accent_border};
    border-radius: {r_md}px;
    color: {accent};
    text-align: left;
    padding: 8px 10px 8px 12px;
    font-weight: 600;
}}
QPushButton#RailWorkbench:hover {{ background: {surface}; border-color: {accent}; }}
QPushButton#RailItem:checked {{
    background: {accent_soft};
    color: {accent};
    font-weight: 600;
}}

/* ------------------------------------------------------------- headings */
#PageTitle {{ font-size: {f_display}pt; font-weight: 600; color: {text}; }}
#PageHint {{ font-size: {f_small}pt; color: {text_dim}; }}
#SectionTitle {{ font-size: {f_body}pt; font-weight: 600; color: {text}; }}
#SectionNote {{ font-size: {f_small}pt; color: {text_hint}; }}
#Divider {{ background: {border}; max-height: 1px; min-height: 1px; border: none; }}
#VDivider {{ background: {border}; max-width: 1px; min-width: 1px; border: none; }}

/* ---------------------------------------------------------------- card */
#Card {{
    background: {surface};
    border: 1px solid {border};
    border-radius: {r_lg}px;
}}
#Inset {{
    background: {surface_2};
    border: 1px solid {border};
    border-radius: {r_md}px;
}}

/* --------------------------------------------------------------- fields */
#FieldLabel {{ font-size: {f_body}pt; color: {text}; }}
#FieldHint {{ font-size: {f_small}pt; color: {text_hint}; }}
#FieldUnit {{ font-size: {f_small}pt; color: {text_hint}; }}

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox {{
    background: {surface};
    border: 1px solid {border_strong};
    border-radius: {r_md}px;
    padding: 3px 7px;
    color: {text};
    selection-background-color: {accent};
    selection-color: #ffffff;
}}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {text_faint}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    background: {surface_2};
    color: {text_faint};
    border-color: {border};
}}
QLineEdit[numeric="true"] {{ font-family: {font_mono}; }}
QLineEdit[invalid="true"] {{ border-color: {err}; background: {err_soft}; }}

/* ------------------------------------------------------------- combobox */
QComboBox {{
    background: {surface};
    border: 1px solid {border_strong};
    border-radius: {r_md}px;
    padding: 3px 7px;
    color: {text};
}}
QComboBox:hover {{ border-color: {text_faint}; }}
QComboBox:focus, QComboBox:on {{ border-color: {accent}; }}
QComboBox:disabled {{
    background: {surface_2}; color: {text_faint}; border-color: {border};
}}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{
    background: {surface};
    border: 1px solid {border_strong};
    border-radius: {r_md}px;
    padding: 4px;
    outline: none;
    selection-background-color: {accent_soft};
    selection-color: {accent};
}}
QComboBox QAbstractItemView::item {{
    padding: 5px 8px; border-radius: {r_sm}px; min-height: 22px;
}}

/* -------------------------------------------------------------- buttons */
QPushButton {{
    background: {surface};
    border: 1px solid {border_strong};
    border-radius: {r_md}px;
    padding: 6px 14px;
    color: {text};
}}
QPushButton:hover {{ background: {surface_2}; border-color: {text_faint}; }}
QPushButton:pressed {{ background: {surface_3}; }}
QPushButton:disabled {{
    color: {text_faint}; border-color: {border}; background: {surface_2};
}}
QPushButton#Primary {{
    background: {accent};
    border: 1px solid {accent};
    color: #ffffff;
    font-weight: 600;
    padding: 7px 18px;
}}
QPushButton#Primary:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QPushButton#Primary:disabled {{
    background: {surface_3}; border-color: {border}; color: {text_faint};
}}
QPushButton#Ghost {{
    background: transparent; border: none; color: {accent}; padding: 5px 8px;
}}
QPushButton#Ghost:hover {{ background: {accent_soft}; }}
QPushButton#Ghost:disabled {{ color: {text_faint}; background: transparent; }}
QPushButton#Danger {{ color: {err}; }}
QPushButton#Danger:hover {{ background: {err_soft}; border-color: {err}; }}
/* the id selector outranks the plain :disabled rule, so restate it here or a
   disabled Stop button keeps its full-strength red */
QPushButton#Danger:disabled {{
    color: {text_faint}; border-color: {border}; background: {surface_2};
}}
QPushButton#IconBtn {{
    background: transparent;
    border: none;
    padding: 5px 7px;
    border-radius: {r_sm}px;
    color: {text_dim};
}}
QPushButton#IconBtn:hover {{ background: {surface_2}; color: {text}; }}
QPushButton#IconBtn:checked {{ background: {accent_soft}; color: {accent}; }}

/* ------------------------------------------------------ check and radio */
QCheckBox, QRadioButton {{ spacing: 7px; color: {text}; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; }}
QCheckBox::indicator {{
    border: 1px solid {border_strong};
    border-radius: {r_sm}px;
    background: {surface};
}}
QCheckBox::indicator:hover {{ border-color: {accent}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QCheckBox::indicator:disabled {{ background: {surface_2}; border-color: {border}; }}
QRadioButton::indicator {{
    border: 1px solid {border_strong};
    border-radius: 8px;
    background: {surface};
}}
QRadioButton::indicator:hover {{ border-color: {accent}; }}
QRadioButton::indicator:checked {{ border: 5px solid {accent}; background: {surface}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {text_faint}; }}

/* --------------------------------------------------------------- tables */
QTreeView, QTableView, QTableWidget, QTreeWidget, QListWidget {{
    background: {surface};
    border: 1px solid {border};
    border-radius: {r_md}px;
    gridline-color: transparent;
    outline: none;
}}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{
    background: {surface};
    color: {text_dim};
    border: none;
    border-bottom: 1px solid {border};
    padding: 7px 8px;
    font-weight: 600;
    font-size: {f_small}pt;
}}
QHeaderView::section:hover {{ color: {text}; }}
QTreeView::item, QTableView::item, QTreeWidget::item, QListWidget::item {{
    padding: 5px 4px;
    border: none;
    color: {text};
}}
QTreeView::item:hover, QTableView::item:hover, QTreeWidget::item:hover {{
    background: {surface_2};
}}
QTreeView::item:selected, QTableView::item:selected,
QTreeWidget::item:selected, QListWidget::item:selected {{
    background: {accent_soft};
    color: {accent};
}}
QTableCornerButton::section {{ background: {surface}; border: none; }}
QTreeView::branch {{ background: transparent; }}

/* ----------------------------------------------------------- scrollbars */
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px 2px 2px 0; }}
QScrollBar::handle:vertical {{
    background: {border_strong}; border-radius: 5px; min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: {text_faint}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0 2px 2px 2px; }}
QScrollBar::handle:horizontal {{
    background: {border_strong}; border-radius: 5px; min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{ background: {text_faint}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* ------------------------------------------------------------- progress */
QProgressBar {{
    background: {surface_3};
    border: none;
    border-radius: 3px;
    max-height: 6px;
    min-height: 6px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}

/* -------------------------------------------------------------- console */
#Console {{
    background: {console_bg};
    color: {console_text};
    border: 1px solid {border};
    border-radius: {r_md}px;
    font-family: {font_mono};
    font-size: {f_small}pt;
    padding: 8px 10px;
    selection-background-color: {accent};
    selection-color: #ffffff;
}}
#ConsoleBar {{ background: {surface}; border-top: 1px solid {border}; }}
#StatusText {{ font-size: {f_body}pt; color: {text_dim}; }}
#MetricKey {{ font-size: {f_micro}pt; color: {text_faint}; }}
#MetricVal {{ font-size: {f_body}pt; color: {text}; font-family: {font_mono}; }}

/* ---------------------------------------------------------------- chips */
/* the neutral chip is borderless: a bordered pill holding "就绪" read as an
   empty input field sitting in the toolbar */
#Chip {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: {r_pill}px;
    padding: 2px 10px;
    font-size: {f_small}pt;
    color: {text_faint};
}}
#ChipOk     {{ background: {ok_soft};     border-color: {ok};            color: {ok};     }}
#ChipWarn   {{ background: {warn_soft};   border-color: {warn};          color: {warn};   }}
#ChipErr    {{ background: {err_soft};    border-color: {err};           color: {err};    }}
#ChipAccent {{ background: {accent_soft}; border-color: {accent_border}; color: {accent}; }}

/* ---------------------------------------------------------------- notes */
#NoteOk   {{ color: {ok};   font-size: {f_small}pt; }}
#NoteWarn {{ color: {warn}; font-size: {f_small}pt; }}
#NoteErr  {{ color: {err};  font-size: {f_small}pt; }}

/* ------------------------------------------------------------- splitter */
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:vertical {{ height: 7px; }}
QSplitter::handle:horizontal {{ width: 7px; }}

/* ----------------------------------------------------------------- menus */
QMenu {{
    background: {surface};
    border: 1px solid {border_strong};
    border-radius: {r_md}px;
    padding: 5px;
}}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: {r_sm}px; }}
QMenu::item:selected {{ background: {accent_soft}; color: {accent}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: 4px 6px; }}

/* --------------------------------------------------------------- dialogs */
QDialog {{ background: {bg}; }}
#DialogTitle {{ font-size: {f_title}pt; font-weight: 600; color: {text}; }}

/* ------------------------------------------- image workbench (D-065) */
#WbHeader {{ background: {surface}; border-bottom: 1px solid {border}; }}
#WbBrand {{ font-size: 13pt; font-weight: 700; color: {text}; letter-spacing: 1px; }}
QPushButton#WbNav {{
    background: transparent; border: none; border-radius: 0;
    padding: 0 14px; font-size: 11pt; color: {text_dim};
}}
QPushButton#WbNav:hover {{ color: {text}; }}
QPushButton#WbNav:checked {{
    color: {accent}; font-weight: 600; border-bottom: 2px solid {accent};
}}
#WbProject {{ font-size: 10pt; font-weight: 500; color: {text}; }}
#WbPath {{ font-size: 9pt; color: {text_hint}; }}
#WbModeBox {{ background: {bg}; border: 1px solid {border}; border-radius: 8px; }}
QPushButton#WbMode {{
    background: transparent; border: none; border-radius: 6px;
    padding: 0 12px; min-height: 26px; max-height: 26px; font-size: 10pt; color: {text_dim};
}}
QPushButton#WbMode:checked {{ background: {surface}; color: {text}; font-weight: 600; }}
#WbSide {{ background: {surface}; }}
#WbSideLeft {{ background: {surface}; border-right: 1px solid {border}; }}
#WbSideRight {{ background: {surface}; border-left: 1px solid {border}; }}
#WbCaption {{ font-size: 9pt; font-weight: 600; color: {text_dim}; padding: 4px 8px; }}
QPushButton#WbItem {{
    background: transparent; border: none; border-radius: 6px;
    text-align: left; padding: 0 10px; min-height: 34px; font-size: 10.5pt; color: {text};
}}
QPushButton#WbItem:hover {{ background: {surface_2}; }}
QPushButton#WbItem:checked {{ background: {accent_soft}; color: {accent}; font-weight: 600; }}
#WbBar {{ background: {surface}; border-bottom: 1px solid {border}; }}
#WbBarTop {{ background: {surface}; border-top: 1px solid {border}; }}
QPushButton#WbTab {{
    background: transparent; border: none; border-radius: 6px;
    padding: 0 12px; min-height: 30px; font-size: 10.5pt; color: {text_dim};
}}
QPushButton#WbTab:hover {{ background: {surface_2}; color: {text}; }}
QPushButton#WbTab:checked {{ background: {accent_soft}; color: {accent}; font-weight: 600; }}
QToolButton#WbTool {{
    background: transparent; border: none; border-radius: 6px;
    min-width: 32px; min-height: 32px; color: {text_dim};
}}
QToolButton#WbTool:hover {{ background: {surface_2}; color: {text}; }}
QToolButton#WbTool:checked {{ background: {accent_soft}; color: {accent}; }}
#WbStale {{ background: {warn_soft}; border-top: 1px solid {border}; }}
#WbStaleText {{ color: {warn}; font-size: 10pt; }}
QPushButton#WbStat {{
    background: {bg}; border: 1px solid {border}; border-radius: 6px;
    text-align: left; padding: 6px 10px;
}}
QPushButton#WbStat:hover {{ border-color: {accent_border}; }}
#WbStatName {{ font-size: 9pt; color: {text_dim}; }}
#WbStatValue {{ font-size: 15pt; font-weight: 600; color: {text}; font-family: {font_mono}; }}
#WbPanelTitle {{ font-size: 12pt; font-weight: 600; color: {text}; }}
#WbBig {{ font-size: 15pt; font-weight: 600; color: {text}; font-family: {font_mono}; }}
#WbParamName {{ font-size: 10.5pt; font-weight: 500; color: {text}; }}
#WbCut {{ font-size: 10pt; color: {text_dim}; }}
QPushButton#WbFold {{
    background: transparent; border: none; border-top: 1px solid {border}; border-radius: 0;
    text-align: left; padding: 0 2px; min-height: 40px; font-size: 10.5pt; color: {text};
}}
QPushButton#WbFold:hover {{ color: {accent}; }}
#WbFoldNote {{ font-size: 9pt; color: {text_hint}; }}
/* ------------------------------------------ data import page (D-066) */
#ExBody {{ background: {bg}; }}
#ExTitle {{ font-size: 17pt; font-weight: 700; color: {text}; }}
#ExSub {{ font-size: 10pt; color: {text_dim}; }}
#ExSection {{ font-size: 13pt; font-weight: 600; color: {text}; }}
#ExSectionSmall {{ font-size: 10pt; font-weight: 600; color: {text}; }}
#ExCard, #ExCardWarn, #ExCardErr {{
    background: {surface}; border: 1px solid {border}; border-radius: 8px;
}}
#ExCardWarn {{ border-color: {warn}; }}
#ExCardErr {{ border-color: {err}; }}
#ExCardName {{ font-size: 10pt; color: {text_dim}; }}
#ExValue {{ font-size: 17pt; font-weight: 600; color: {text}; font-family: {font_mono}; }}
#ExNote {{ font-size: 9pt; color: {text_dim}; }}
#ExBadge, #ExBadgeOk, #ExBadgeWarn, #ExBadgeErr, #ExBadgeAccent {{
    border-radius: 4px; padding: 2px 8px; font-size: 9pt; font-weight: 500;
    background: {surface_2}; color: {text_dim};
}}
#ExBadgeOk {{ background: {select_soft}; color: {select}; }}
#ExBadgeWarn {{ background: {warn_soft}; color: {warn}; }}
#ExBadgeErr {{ background: {err_soft}; color: {err}; }}
#ExBadgeAccent {{ background: {accent_soft}; color: {accent}; }}
#ExAlertWarn {{ background: {warn_soft}; border-radius: 8px; }}
#ExAlertErr {{ background: {err_soft}; border-radius: 8px; }}
#ExAlertWarn #ExAlertText {{ color: {warn}; font-size: 10.5pt; }}
#ExAlertErr #ExAlertText {{ color: {err}; font-size: 10.5pt; }}
#ExDataset, #ExDatasetSel {{
    background: {surface}; border: 2px solid {border}; border-radius: 8px;
}}
#ExDatasetSel {{ border-color: {accent}; }}
#ExDataset:focus {{ border-color: {accent_border}; }}
#ExThumb {{
    background: #101317; color: #a5b2c3; border-top-left-radius: 6px;
    border-top-right-radius: 6px; font-size: 9pt;
}}
#ExCardTitle {{ font-size: 10.5pt; font-weight: 600; color: {text}; }}
#ExState {{ font-size: 9pt; color: {text_dim}; }}
#ExStateOk {{ font-size: 9pt; color: {select}; }}
#ExStateWarn {{ font-size: 9pt; color: {warn}; }}
#ExColHead {{ font-size: 9pt; font-weight: 600; color: {text_dim}; }}
#ExFactName {{ font-size: 10pt; font-weight: 500; color: {text}; }}
#ExFactValue {{ font-size: 10pt; color: {text}; }}
QPushButton#ExOpen {{
    background: transparent; border: 1px dashed {border_strong}; border-radius: 6px;
    color: {accent}; min-height: 32px;
}}
QPushButton#ExOpen:hover {{ border-color: {accent}; background: {accent_soft}; }}
/* ------------------------------------------ results page (D-067) */
#ExAlertOk {{ background: {select_soft}; border-radius: 8px; }}
#ExAlertOk #ExAlertText {{ color: {select}; font-size: 10.5pt; }}
#RsExploreTitle {{ color: {warn}; font-size: 10.5pt; font-weight: 700; }}
#RsCaption {{
    background: rgba(11, 14, 18, 200); color: #e6ebf2; border-radius: 6px;
    padding: 5px 10px; font-size: 10pt;
}}
#RsKpi {{ background: {bg}; border-radius: 6px; }}
#RsKpiName {{ font-size: 9pt; color: {text_dim}; }}
#RsKpiValue {{ font-size: 13pt; font-weight: 600; color: {text}; font-family: {font_mono}; }}
#RsTitle {{ font-size: 16pt; font-weight: 700; color: {text}; }}
#RsChartTitle {{ font-size: 10pt; font-weight: 600; color: {text}; }}
#RsFigure {{ background: {surface}; border: 1px solid {border}; border-radius: 8px; }}
QSlider#WbFrameSlider::groove:horizontal {{ height: 6px; background: {border}; border-radius: 3px; }}
QSlider#WbFrameSlider::sub-page:horizontal {{ background: {accent}; border-radius: 3px; }}
QSlider#WbFrameSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -5px 0; border-radius: 8px;
    background: {surface}; border: 2px solid {accent};
}}
"""
