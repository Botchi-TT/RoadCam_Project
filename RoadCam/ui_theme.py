PALETTES = {
    "dark": dict(BG="#0d1420", PANEL="#151e2d", PANEL_2="#1a2537", BORDER="#29364c",
                 TEXT="#dce5f3", MUTED="#8a9ab1", ACCENT="#4485ff",
                 SELECTED="#273d62", CANVAS="#0b0e14"),
    "light": dict(BG="#f1f4f8", PANEL="#ffffff", PANEL_2="#edf2f7", BORDER="#d9e1eb",
                  TEXT="#182639", MUTED="#66768a", ACCENT="#2563eb",
                  SELECTED="#e3ecff", CANVAS="#e4e9f0"),
}

P = dict(PALETTES["dark"])


def set_palette(theme_name):
    key = theme_name if theme_name in PALETTES else "dark"
    P.update(PALETTES[key]) 
    return P


def canvas_style():
    return f"background: transparent; color: {P['MUTED']}; font-size: 16px;"


def build_stylesheet(palette=None):
    c = palette or P
    BG, PANEL, PANEL_2, BORDER, TEXT, MUTED, ACCENT, selected, canvas_bg = (
        c[k] for k in ("BG", "PANEL", "PANEL_2", "BORDER", "TEXT", "MUTED",
                       "ACCENT", "SELECTED", "CANVAS")
    )
    return f"""
        QWidget {{ background: {BG}; color: {TEXT}; font-family: 'Segoe UI'; font-size: 11px; }}
        QWidget {{ background: {BG}; color: {TEXT}; font-family: 'Segoe UI'; font-size: 11px; }}
                    QMenuBar, QToolBar, QStatusBar {{ background: {PANEL}; border: none; padding: 5px; }}
                    QMenuBar::item {{ padding: 5px 9px; background: transparent; }}
                    QMenu, QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 5px; }}
                    QMenu::item {{ padding: 7px 20px; }}
                    QMenu::item:selected, QListWidget::item:selected {{ background: {selected}; color: {TEXT}; }}
                    QToolBar {{ spacing: 5px; border-bottom: 1px solid {BORDER}; }}
                    QToolBar#tools {{ border-right: 1px solid {BORDER}; padding: 8px 5px; }}
                    QLabel#logo {{ font-size: 14px; font-weight: 600; padding: 5px 12px; }}
                    QLabel#toolTitle {{ font-size: 11px; font-weight: 700; color: {MUTED}; padding: 8px 5px; }}
                    QLabel#toolSection {{ font-size: 10px; font-weight: 600; color: {MUTED}; padding: 12px 5px 4px; }}
                    QLabel#muted {{ color: {MUTED}; }}
                    QLabel#cardTitle {{ font-size: 13px; font-weight: 600; }}
                    QLabel#resultValue {{ font-weight: 600; }}
                    QFrame#welcome {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 18px; }}
                    QFrame#welcome QLabel {{ background: transparent; border: none; }}
                    QLabel#welcomeTitle {{ font-size: 32px; font-weight: 700; }}
                    QLabel#welcomeSubtitle {{ font-size: 14px; color: {MUTED}; }}
                    QLabel#eyebrow {{ color: {ACCENT}; font-size: 11px; font-weight: 700; }}
                    QFrame#card QPushButton#ratio {{ padding: 4px 2px; font-size: 11px; font-weight: 600; }}
                    QPushButton#openWelcome {{ background: {ACCENT}; color: white; border: none; padding: 13px 26px; font-weight: 600; }}
                    QFrame#card, QFrame#resultCard {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; border-top: 2px solid {ACCENT}; }}
                    QFrame#resultCard {{ border-top-color: #e9a34e; }}
                    QFrame#card QWidget, QFrame#resultCard QWidget {{ background: transparent; }}
                    QFrame#card QPushButton#adjustHead {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 7px; padding: 0 12px; text-align: left; }}
                    QFrame#card QPushButton#adjustHead:hover {{ background: {selected}; border-color: {ACCENT}; }}
                    QFrame#card QPushButton#adjustHead:checked {{ background: {selected}; border-color: {ACCENT}; }}
                    QPushButton, QToolButton {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 7px; padding: 6px 8px; }}
                    QPushButton:hover, QToolButton:hover {{ background: {selected}; border-color: {ACCENT}; }}
                    QPushButton:checked, QToolButton:checked {{ background: {selected}; border-color: {ACCENT}; color: {ACCENT}; }}
                    QPushButton#tool {{ text-align: left; background: transparent; border: 1px solid transparent; padding: 8px 7px; }}
                    QPushButton#tool:checked {{ background: {selected}; color: {ACCENT}; border-color: {BORDER}; }}
                    QPushButton#primary, QFrame#card QPushButton#primary {{ background: {ACCENT}; color: white; border-color: {ACCENT}; font-weight: 600; }}
                    QPushButton:disabled, QToolButton:disabled {{ color: {MUTED}; }}
                    QComboBox, QSpinBox, QDoubleSpinBox {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 7px; min-height: 20px; }}
                    QFrame#card QComboBox, QFrame#card QSpinBox, QFrame#card QDoubleSpinBox {{ background: {PANEL_2}; color: {TEXT}; }}
                    QFrame#card QComboBox QAbstractItemView, QComboBox QAbstractItemView {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; selection-background-color: {selected}; selection-color: {TEXT}; }}
                    QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected {{ background: {selected}; color: {TEXT}; }}
                    QTabWidget::pane {{ border: none; padding-top: 7px; }}
                    QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 7px 7px; border-bottom: 2px solid transparent; }}
                    QTabBar::tab:selected {{ color: {ACCENT}; border-bottom-color: {ACCENT}; font-weight: 600; }}
                    QScrollArea {{ background: {canvas_bg}; border: 1px solid {BORDER}; border-radius: 10px; }}
                    QScrollArea > QWidget > QWidget {{ background: {canvas_bg}; }}
                    QScrollArea#inspectorScroll {{ background: transparent; border: none; }}
                    QScrollArea#inspectorScroll > QWidget > QWidget {{ background: {BG}; }}
                    QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
                    QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
                    QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; margin: -5px 0; border-radius: 7px; }}
                    QScrollBar {{ background: transparent; width: 8px; height: 8px; }}
                    QScrollBar::handle {{ background: {BORDER}; border-radius: 4px; min-height: 25px; min-width: 25px; }}
                    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
                    QListWidget {{ background: transparent; border: none; outline: none; }}
                    QListWidget::item {{ padding: 9px 6px; border-radius: 5px; }}
                    QSplitter::handle {{ background: {BG}; }}
                    QStatusBar {{ border-top: 1px solid {BORDER}; }}
                    QStatusBar QLabel {{ color: {MUTED}; padding: 2px 8px; }}
    """