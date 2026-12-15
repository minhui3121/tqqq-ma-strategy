"""Send a daily QQQ/TQQQ signal report email.

This script computes the latest strategy state from Yahoo Finance data and emails a summary with:
- Latest QQQ close, SMA80, SMA190
- Distance from each SMA
- Target position signal
- Action guidance for next market open

Use --dry-run to print the message without sending.
"""

from __future__ import annotations

import argparse
import os
import smtplib
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

BACKTEST_DIR = Path(__file__).resolve().parents[1] / "backtest"
if str(BACKTEST_DIR) not in sys.path:
    sys.path.insert(0, str(BACKTEST_DIR))

from src.strategy import generate_signals


@dataclass(frozen=True)
class DailySignalReport:
    """Values shared by the plain-text and HTML report formats."""

    signal_date: str
    generated_at: str
    qqq_close: float
    short_ma: int
    short_ma_value: float
    long_ma: int
    long_ma_value: float
    short_ma_distance: float
    long_ma_distance: float
    previous_target: int
    current_target: int
    action: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send daily strategy email report.")
    parser.add_argument(
        "--to",
        action="append",
        default=None,
        help="Recipient email address. Repeat --to or use comma-separated values.",
    )
    parser.add_argument(
        "--from-email",
        default=None,
        help="From email address. Defaults to SMTP user.",
    )
    parser.add_argument(
        "--smtp-host",
        default=os.getenv("SMTP_HOST", "smtp.gmail.com"),
        help="SMTP host.",
    )
    parser.add_argument(
        "--smtp-port",
        type=int,
        default=int(os.getenv("SMTP_PORT", "587")),
        help="SMTP port.",
    )
    parser.add_argument(
        "--smtp-user",
        default=os.getenv("SMTP_USER"),
        help="SMTP username/login.",
    )
    parser.add_argument(
        "--smtp-password",
        default=os.getenv("SMTP_PASSWORD"),
        help="SMTP password/app password.",
    )
    parser.add_argument(
        "--smtp-password-file",
        default=None,
        help="Path to a file containing SMTP password.",
    )
    parser.add_argument(
        "--short-ma",
        type=int,
        default=80,
        help="Short moving-average period.",
    )
    parser.add_argument(
        "--long-ma",
        type=int,
        default=190,
        help="Long moving-average period.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=500,
        help="Calendar days of history to fetch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print email content without sending.",
    )
    return parser.parse_args()


def parse_recipients(to_args: list[str] | None, env_value: str | None) -> list[str]:
    raw_recipients = [*(to_args or [])]
    if env_value:
        raw_recipients.append(env_value)

    recipients = (
        address.strip()
        for raw_recipient in raw_recipients
        for address in raw_recipient.replace(";", ",").split(",")
        if address.strip()
    )
    return list(dict.fromkeys(recipients))


def position_text(position: int) -> str:
    return "LONG" if int(position) == 1 else "CASH"


def action_text(today_target: int, yesterday_target: int) -> str:
    if today_target != yesterday_target:
        if today_target == 1:
            return "BUY TQQQ at next market open"
        return "SELL TQQQ at next market open"
    if today_target == 1:
        return "HOLD LONG"
    return "STAY IN CASH"


def pct_distance(value: float, anchor: float) -> float:
    if anchor == 0:
        return 0.0
    return ((value / anchor) - 1.0) * 100.0


def _flatten_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance columns if it returns a MultiIndex."""

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


def download_yahoo_ticker(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Download daily ticker data directly from Yahoo Finance."""

    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No Yahoo Finance data returned for {ticker}.")

    data = _flatten_columns(data)
    data = data.sort_index(ascending=True).copy()
    data = data.loc[~data.index.duplicated(keep="first")]
    data.index = pd.to_datetime(data.index)
    return data


def build_report(args: argparse.Namespace) -> tuple[str, str, str]:
    """Fetch current prices and build the subject, plain-text, and HTML report."""

    end_date = datetime.utcnow().date() + timedelta(days=1)
    start_date = end_date - timedelta(days=args.lookback_days)

    qqq_data = download_yahoo_ticker("QQQ", str(start_date), str(end_date))
    tqqq_data = download_yahoo_ticker("TQQQ", str(start_date), str(end_date))
    qqq_signal_prices = qqq_data[["Close"]].rename(columns={"Close": "QQQ_Close"})
    tqqq_execution_prices = tqqq_data[["Open", "Close"]].rename(
        columns={"Open": "TQQQ_Open", "Close": "TQQQ_Close"}
    )
    merged_prices = qqq_signal_prices.join(tqqq_execution_prices, how="inner")
    merged_prices = merged_prices.dropna(subset=["QQQ_Close", "TQQQ_Open", "TQQQ_Close"])
    signals = generate_signals(
        merged_prices,
        short_window=args.short_ma,
        long_window=args.long_ma,
    )

    if signals.empty:
        raise ValueError("No signal data available.")

    latest_signal = signals.iloc[-1]
    previous_signal = signals.iloc[-2] if len(signals) > 1 else latest_signal
    qqq_close = float(latest_signal["QQQ_Close"])
    short_ma_value = float(latest_signal["sma80"])
    long_ma_value = float(latest_signal["sma190"])
    current_target = int(latest_signal["target_position"])
    previous_target = int(previous_signal["target_position"])
    signal_date = pd.Timestamp(signals.index[-1]).strftime("%Y-%m-%d")
    generated_at = datetime.now(ZoneInfo("America/Toronto")).strftime("%Y-%m-%d %H:%M %Z")
    report = DailySignalReport(
        signal_date=signal_date,
        generated_at=generated_at,
        qqq_close=qqq_close,
        short_ma=args.short_ma,
        short_ma_value=short_ma_value,
        long_ma=args.long_ma,
        long_ma_value=long_ma_value,
        short_ma_distance=pct_distance(qqq_close, short_ma_value),
        long_ma_distance=pct_distance(qqq_close, long_ma_value),
        previous_target=previous_target,
        current_target=current_target,
        action=action_text(current_target, previous_target),
    )

    subject = f"Daily QQQ/TQQQ Signal Report - {signal_date}"
    return subject, _format_text_body(report), _format_html_body(report)


def _format_text_body(report: DailySignalReport) -> str:
    return (
        f"Daily Strategy Report\n"
        f"Generated: {report.generated_at}\n"
        f"Signal Date: {report.signal_date}\n\n"
        f"Signal Asset (QQQ):\n"
        f"- QQQ Close: {report.qqq_close:.2f}\n"
        f"- SMA{report.short_ma}: {report.short_ma_value:.2f}\n"
        f"- SMA{report.long_ma}: {report.long_ma_value:.2f}\n"
        f"- Distance to SMA{report.short_ma}: {report.short_ma_distance:+.2f}%\n"
        f"- Distance to SMA{report.long_ma}: {report.long_ma_distance:+.2f}%\n\n"
        f"Positioning:\n"
        f"- Yesterday target: {position_text(report.previous_target)}\n"
        f"- Today target: {position_text(report.current_target)}\n"
        f"- Action: {report.action}\n\n"
        f"Execution model:\n"
        f"- Signals are based on QQQ close\n"
        f"- Trades execute at next trading day TQQQ open\n"
    )


def _format_html_body(report: DailySignalReport) -> str:
    action_background_color = (
        "#1f7a1f" if "BUY" in report.action or "HOLD" in report.action else "#8a1f1f"
    )
    return f"""<!doctype html>
<html>
    <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <style>
            body, table, td {{
                -webkit-text-size-adjust: 100%;
                -ms-text-size-adjust: 100%;
            }}
            .wrap {{
                width: 100%;
                padding: 18px 10px;
            }}
            .card {{
                width: 100%;
                max-width: 560px;
                background: #ffffff;
                border: 1px solid #d8e0ee;
                border-radius: 12px;
                overflow: hidden;
            }}
            .header {{
                padding: 18px 20px;
                background: #1d2433;
                color: #ffffff;
            }}
            .title {{
                font-size: 22px;
                font-weight: 700;
                line-height: 1.2;
            }}
            .subtitle {{
                opacity: 0.9;
                margin-top: 5px;
                font-size: 13px;
                line-height: 1.35;
            }}
            .section {{
                padding: 18px 20px;
            }}
            .section-title {{
                font-size: 16px;
                font-weight: 700;
                margin-bottom: 10px;
            }}
            .metrics td {{
                padding: 11px 10px;
                border-bottom: 1px solid #e6ecf7;
                font-size: 14px;
            }}
            .metrics tr:nth-child(odd) {{
                background: #f8faff;
            }}
            .metrics td:last-child {{
                text-align: right;
                font-weight: 700;
            }}
            .action {{
                margin-top: 12px;
                padding: 12px 14px;
                border-radius: 9px;
                color: #ffffff;
                font-weight: 700;
                font-size: 14px;
                display: inline-block;
            }}
            .footer {{
                padding: 14px 20px 20px 20px;
                background: #f8faff;
                color: #4a5568;
                font-size: 12px;
                line-height: 1.55;
            }}
            @media only screen and (max-width: 480px) {{
                .wrap {{
                    padding: 10px 6px;
                }}
                .header {{
                    padding: 16px 14px;
                }}
                .section {{
                    padding: 14px;
                }}
                .footer {{
                    padding: 12px 14px 16px 14px;
                }}
                .title {{
                    font-size: 20px;
                }}
                .subtitle {{
                    font-size: 12px;
                }}
                .section-title {{
                    font-size: 15px;
                }}
                .metrics td {{
                    font-size: 14px;
                    padding: 10px 8px;
                }}
            }}
        </style>
    </head>
    <body
        style="margin:0;padding:0;background:#f3f6fb;font-family:Segoe UI,Arial,sans-serif;color:#1d2433;"
    >
        <table role="presentation" width="100%" cellspacing="0" cellpadding="0" class="wrap">
            <tr>
                <td align="center">
                    <table role="presentation" cellspacing="0" cellpadding="0" class="card">
                        <tr>
                            <td class="header">
                                <div class="title">Daily Strategy Report</div>
                                <div class="subtitle">
                                    Signal Date: {report.signal_date}<br/>
                                    Generated: {report.generated_at}
                                </div>
                            </td>
                        </tr>
                        <tr>
                            <td class="section">
                                <div class="section-title">Signal Asset (QQQ)</div>
                                <table
                                    role="presentation"
                                    width="100%"
                                    cellspacing="0"
                                    cellpadding="0"
                                    class="metrics"
                                    style="
                                        border-collapse:collapse;
                                        border:1px solid #d8e0ee;
                                        border-radius:8px;
                                        overflow:hidden;
                                    "
                                >
                                    <tr>
                                        <td>QQQ Close</td>
                                        <td>{report.qqq_close:.2f}</td>
                                    </tr>
                                    <tr>
                                        <td>SMA{report.short_ma}</td>
                                        <td>{report.short_ma_value:.2f}</td>
                                    </tr>
                                    <tr>
                                        <td>SMA{report.long_ma}</td>
                                        <td>{report.long_ma_value:.2f}</td>
                                    </tr>
                                    <tr>
                                        <td>Distance to SMA{report.short_ma}</td>
                                        <td>{report.short_ma_distance:+.2f}%</td>
                                    </tr>
                                    <tr>
                                        <td>Distance to SMA{report.long_ma}</td>
                                        <td>{report.long_ma_distance:+.2f}%</td>
                                    </tr>
                                </table>
                            </td>
                        </tr>
                        <tr>
                            <td class="section" style="padding-top:0;">
                                <div class="section-title">Positioning</div>
                                <div style="font-size:14px;line-height:1.75;">
                                    Yesterday target: <b>{position_text(report.previous_target)}</b><br/>
                                    Today target: <b>{position_text(report.current_target)}</b>
                                </div>
                                <div class="action" style="background:{action_background_color};">
                                    Action: {report.action}
                                </div>
                            </td>
                        </tr>
                        <tr>
                            <td class="footer">
                                <b>Execution model</b><br/>
                                Signals are based on QQQ close. Trades execute at next trading day TQQQ open.
                            </td>
                        </tr>
                    </table>
                </td>
            </tr>
        </table>
    </body>
</html>
"""


def send_email(
    smtp_host: str,
    smtp_port: int,
    smtp_user: str,
    smtp_password: str,
    from_email: str,
    to_emails: list[str],
    subject: str,
    text_body: str,
    html_body: str,
) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_email
    msg["To"] = ", ".join(to_emails)
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.send_message(msg, to_addrs=to_emails)


def main() -> None:
    args = parse_args()

    recipients = parse_recipients(args.to, os.getenv("REPORT_TO"))

    if not recipients:
        raise ValueError("Missing recipient: set --to or REPORT_TO.")

    if args.smtp_password_file and not args.smtp_password:
        with open(args.smtp_password_file, "r", encoding="utf-8") as f:
            args.smtp_password = f.read().strip()

    if not args.dry_run:
        if not args.smtp_user:
            raise ValueError("Missing SMTP credentials: set --smtp-user or SMTP_USER.")
        if not args.smtp_password:
            raise ValueError(
                "Missing SMTP credentials: set --smtp-password, SMTP_PASSWORD, "
                "or --smtp-password-file."
            )

    from_email = args.from_email or args.smtp_user or "noreply@example.com"

    subject, text_body, html_body = build_report(args)

    if args.dry_run:
        print(subject)
        print("-" * 70)
        print(text_body)
        return

    send_email(
        smtp_host=args.smtp_host,
        smtp_port=args.smtp_port,
        smtp_user=args.smtp_user,
        smtp_password=args.smtp_password,
        from_email=from_email,
        to_emails=recipients,
        subject=subject,
        text_body=text_body,
        html_body=html_body,
    )
    print(f"Email sent to: {', '.join(recipients)}")


if __name__ == "__main__":
    main()
