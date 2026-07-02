"""Inline keyboards for the Telegram UI."""

from __future__ import annotations

from typing import List, Tuple

from telegram import InlineKeyboardButton, InlineKeyboardMarkup


def main_menu() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("📊 Portfolio", callback_data="menu:portfolio"),
            InlineKeyboardButton("⚠️ Risk", callback_data="menu:risk"),
        ],
        [
            InlineKeyboardButton("📋 Positions", callback_data="menu:positions"),
            InlineKeyboardButton("⚙️ Settings", callback_data="menu:settings"),
        ],
        [InlineKeyboardButton("❓ Help", callback_data="menu:help")],
    ])


def back_and_refresh(refresh_data: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("🔄 Refresh", callback_data=refresh_data),
        InlineKeyboardButton("🏠 Menu", callback_data="menu:main"),
    ]])


def positions_keyboard(positions) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(
            f"❌ Close {p.side} {p.size:g} {p.symbol}", callback_data=f"rm:{p.id}"
        )]
        for p in positions
    ]
    rows.append([
        InlineKeyboardButton("🔄 Refresh", callback_data="menu:positions"),
        InlineKeyboardButton("🏠 Menu", callback_data="menu:main"),
    ])
    return InlineKeyboardMarkup(rows)


def hedge_proposal_keyboard(
    entries: List[Tuple[str, str, bool]], show_quick_actions: bool = True
) -> InlineKeyboardMarkup:
    """entries: (token, short_label, supports_partial) per pending proposal.

    Perp hedges additionally offer partial (50%) and gradual (TWAP) execution
    to reduce market impact.
    """
    rows = []
    for token, label, supports_partial in entries:
        rows.append([InlineKeyboardButton(f"✅ Hedge Now — {label}",
                                          callback_data=f"hx:{token}")])
        if supports_partial:
            rows.append([
                InlineKeyboardButton("½ Hedge 50%", callback_data=f"hx50:{token}"),
                InlineKeyboardButton("🐢 TWAP ×4", callback_data=f"twap:{token}"),
            ])
    if show_quick_actions:
        rows.append([
            InlineKeyboardButton("📈 View Analytics", callback_data="view:analytics"),
            InlineKeyboardButton("🎚 Adjust Threshold", callback_data="adj"),
        ])
    rows.append([
        InlineKeyboardButton("🔕 Mute 1h", callback_data="mute:3600"),
        InlineKeyboardButton("✖️ Dismiss", callback_data="dismiss"),
    ])
    return InlineKeyboardMarkup(rows)


def adjust_threshold_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("Δ limit +25%", callback_data="adj:delta:1.25"),
            InlineKeyboardButton("Δ limit −25%", callback_data="adj:delta:0.8"),
        ],
        [
            InlineKeyboardButton("VaR limit +25%", callback_data="adj:var:1.25"),
            InlineKeyboardButton("VaR limit −25%", callback_data="adj:var:0.8"),
        ],
        [InlineKeyboardButton("🏠 Menu", callback_data="menu:main")],
    ])


def alerts_keyboard(alerts) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(f"🗑 {a.describe()}", callback_data=f"al_rm:{a.id}")]
        for a in alerts
    ]
    rows.append([InlineKeyboardButton("🏠 Menu", callback_data="menu:main")])
    return InlineKeyboardMarkup(rows)


def settings_keyboard(thresholds) -> InlineKeyboardMarkup:
    def onoff(flag: bool, label: str) -> str:
        return f"{'🟢' if flag else '🔴'} {label} — tap to toggle"

    return InlineKeyboardMarkup([
        [InlineKeyboardButton(onoff(thresholds.monitoring_enabled, "Monitoring"),
                              callback_data="set:mon")],
        [InlineKeyboardButton(onoff(thresholds.auto_hedge, "Auto-hedge"),
                              callback_data="set:auto")],
        [InlineKeyboardButton(onoff(thresholds.dynamic_rebalance, "Dynamic rebalance"),
                              callback_data="set:dyn")],
        [
            InlineKeyboardButton("🎚 Adjust limits", callback_data="adj"),
            InlineKeyboardButton("🏠 Menu", callback_data="menu:main"),
        ],
    ])
