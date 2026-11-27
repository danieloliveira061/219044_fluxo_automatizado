#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Envia o relatorio por e-mail (Gmail API via gws) com anexos.

Uso:
  python3 automation/send_email.py \
      --to danieloliveirasilva061@gmail.com \
      --subject "Relatorio diario de desempenho" \
      --body-file reports/daily/2026-01-01_0800/resumo_email.md \
      --attach reports/daily/2026-01-01_0800.zip \
      --attach reports/daily/2026-01-01_0800/relatorio_desempenho.md

Sem --send, o script apenas grava o .eml em --out-dir (modo de verificacao).
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import subprocess
import sys
from email.message import EmailMessage
from pathlib import Path


def build_message(to: list[str], subject: str, body: str, attachments: list[Path], sender: str | None) -> EmailMessage:
    msg = EmailMessage()
    msg["To"] = ", ".join(to)
    msg["Subject"] = subject
    if sender:
        msg["From"] = sender
    msg.set_content(body)
    for path in attachments:
        if not path.exists():
            raise FileNotFoundError(f"Anexo nao encontrado: {path}")
        ctype, _ = mimetypes.guess_type(path.name)
        maintype, subtype = (ctype or "application/octet-stream").split("/", 1)
        msg.add_attachment(path.read_bytes(), maintype=maintype, subtype=subtype, filename=path.name)
    return msg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--to", required=True, action="append", help="Destinatario (repetivel)")
    parser.add_argument("--subject", required=True)
    parser.add_argument("--body-file", required=True, help="Arquivo texto com o corpo do e-mail")
    parser.add_argument("--attach", action="append", default=[], help="Anexo (repetivel)")
    parser.add_argument("--from", dest="sender", default=None, help="Remetente (padrao: conta autenticada)")
    parser.add_argument("--out-dir", default="reports/daily", help="Diretorio do .eml de verificacao")
    parser.add_argument("--send", action="store_true", help="Envia de fato; sem esta flag apenas grava o .eml")
    args = parser.parse_args()

    body_path = Path(args.body_file)
    if not body_path.exists():
        print(f"ERRO: corpo nao encontrado: {body_path}", file=sys.stderr)
        return 2
    attachments = [Path(p) for p in args.attach]
    msg = build_message(args.to, args.subject, body_path.read_text(encoding="utf-8"), attachments, args.sender)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eml_path = out_dir / (body_path.stem + ".eml")
    eml_path.write_bytes(bytes(msg))

    if not args.send:
        print(f"MODO VERIFICACAO: mensagem gravada em {eml_path}")
        print(f"Anexos: {[a.name for a in attachments]}")
        return 0

    raw = base64.urlsafe_b64encode(bytes(msg)).decode("ascii")
    payload = json.dumps({"raw": raw})
    result = subprocess.run(
        ["gws", "gmail", "users", "messages", "send", "--params", json.dumps({"userId": "me"}), "--json", payload],
        text=True, capture_output=True,
    )
    if result.returncode != 0:
        print(result.stdout.strip(), file=sys.stderr)
        print(result.stderr.strip(), file=sys.stderr)
        print("Falha no envio. Verifique a autorizacao do conector Gmail.", file=sys.stderr)
        return 1
    print(result.stdout.strip() or "E-mail enviado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
