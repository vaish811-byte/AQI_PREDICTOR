"""
Sends AQI threshold alerts via Telegram or email.

Telegram setup (free, ~2 min):
1. Open Telegram, search for "BotFather", start a chat, send /newbot
2. Follow prompts -> BotFather gives you a bot token (looks like 123456:ABC-xyz)
3. Search for your new bot by its username, click Start (send it any message)
4. Get your chat_id by visiting:
   https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates
   (send your bot a message first, then open that URL -- look for "chat":{"id": ...})
5. Put both values in .env as TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID

Email setup (Gmail example):
1. Enable 2-Step Verification on your Google account
2. Create an "App Password" at https://myaccount.google.com/apppasswords
3. Put your Gmail address + that app password in .env
"""

import smtplib
from email.mime.text import MIMEText

import requests

from src.config import (
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID,
    EMAIL_ADDRESS, EMAIL_APP_PASSWORD, EMAIL_SMTP_HOST, EMAIL_SMTP_PORT,
)


def send_telegram_alert(message: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing in .env)")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        resp = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=10)
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"Telegram alert failed: {e}")
        return False


def send_email_alert(to_address: str, subject: str, body: str) -> bool:
    if not EMAIL_ADDRESS or not EMAIL_APP_PASSWORD:
        print("Email not configured (EMAIL_ADDRESS / EMAIL_APP_PASSWORD missing in .env)")
        return False
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = EMAIL_ADDRESS
        msg["To"] = to_address

        with smtplib.SMTP(EMAIL_SMTP_HOST, EMAIL_SMTP_PORT) as server:
            server.starttls()
            server.login(EMAIL_ADDRESS, EMAIL_APP_PASSWORD)
            server.sendmail(EMAIL_ADDRESS, [to_address], msg.as_string())
        return True
    except Exception as e:
        print(f"Email alert failed: {e}")
        return False


def build_alert_message(city: str, aqi: float, label: str) -> str:
    return (
        f"🚨 AQI Alert for {city}\n"
        f"Current predicted AQI: {aqi:.0f} ({label})\n"
        f"This crossed your subscribed threshold.\n"
        f"Sent by your AQI Predictor project."
    )
