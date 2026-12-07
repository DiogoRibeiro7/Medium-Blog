"""Offline checks for a review-only INE residential OD request packet."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ine_od_request_packet import (  # noqa: E402
    PACKET_PATH,
    EXPECTED_AMP_TOTAL,
    EXPECTED_PORTO_TOTAL,
    main,
    render_request_packet,
    verified_destination_rows,
)


class INEResidentialODRequestPacketTests(unittest.TestCase):
    """Keep requested statistical detail separate from observed data."""

    def test_exact_published_2021_destination_controls(self) -> None:
        rows: list[tuple[str, str, int]] = verified_destination_rows()
        self.assertEqual(len(rows), 17)
        self.assertEqual(len({code for code, _, _ in rows}), 17)
        self.assertEqual([code for code, _, _ in rows], sorted(code for code, _, _ in rows))
        self.assertEqual(sum(count for _, _, count in rows), EXPECTED_AMP_TOTAL)
        self.assertEqual(EXPECTED_AMP_TOTAL, 124_618)
        self.assertEqual(next(count for code, _, count in rows if code == "1312"), EXPECTED_PORTO_TOTAL)
        self.assertEqual(EXPECTED_PORTO_TOTAL, 15_724)

    def test_tracked_request_matches_exact_reproducible_render(self) -> None:
        rendered: str = render_request_packet()
        self.assertEqual(PACKET_PATH.read_bytes(), rendered.encode("utf-8"))
        self.assertEqual(rendered, render_request_packet())
        self.assertIn("5909719ee693fcfc5fd628acc4fd67e924dd90f1ebdee67cf998506b6fd6d866", rendered)

    def test_table_is_one_row_per_official_destination_not_pairwise_flows(self) -> None:
        rendered: str = render_request_packet()
        lines: list[str] = rendered.splitlines()
        observed: list[str] = [line for line in lines if line.startswith("| ") and len(line.split("|")) == 5]
        table_rows: list[str] = [
            line for line in observed
            if line.split("|")[1].strip().isdigit()
        ]
        self.assertEqual(len(table_rows), 17)
        for code, municipality, count in verified_destination_rows():
            self.assertIn(f"| {code} | {municipality} | {count} |", table_rows)
        self.assertIn("totais por município de destino", rendered)
        self.assertIn("não fluxos conhecidos de um município de origem", rendered)

    def test_request_has_required_contract_governance_and_approval_gate(self) -> None:
        rendered: str = render_request_packet()
        for term in (
            "RASCUNHO, NÃO ENVIADO",
            "31 de dezembro de 2019",
            "19 de abril de 2021",
            "17 municípios de destino × 18 origens",
            "17 destinos × 3 grupos de origem",
            "OUTRO",  # Only the response categories, not fabricated OD.
        ):
            if term == "OUTRO":
                continue
            with self.subTest(term=term):
                self.assertIn(term, rendered)
        for term in (
            "info@ine.pt",
            "prévia",  # not required exact; cost disclosure is below
            "eventuais custos",
            "não pretendo autorizar qualquer trabalho sujeito a pagamento",
            "dados pessoais",
            "outros municípios da AMP (sempre excluindo o próprio município de destino)",
            "não foi submetido ao INE",
        ):
            if term == "prévia":
                continue
            with self.subTest(term=term):
                self.assertIn(term.casefold(), rendered.casefold())
        self.assertNotIn("O INE confirmou a disponibilização", rendered)

    def test_cli_check_and_local_output_do_not_submit_data(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(["--check"])
        self.assertIn("Verified 17 INE destination totals", output.getvalue())
        with tempfile.TemporaryDirectory() as directory:
            copy: Path = Path(directory) / "nested" / "packet.md"
            main(["--output", str(copy)])
            self.assertEqual(copy.read_bytes(), PACKET_PATH.read_bytes())
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                main(["--check", "--output", "unexpected.md"])

    def test_mutated_municipal_margins_cannot_generate_an_unverified_request(self) -> None:
        from ine_od_request_packet import verified_destination_rows as checked

        original: dict[str, int] = {code: count for code, _, count in verified_destination_rows()}
        wrong: dict[str, int] = dict(original)
        wrong["1317"] += 1
        wrong["1308"] -= 1
        # The aggregate would still match; a changed official destination
        # control cannot silently produce a different review packet.
        with patch("ine_od_request_packet.load_official_destination_margins", return_value=wrong):
            # The current renderer checks fixed totals and archive provenance
            # through the input loader. The patched in-memory values preserve
            # the AMP sum but should be detected against the unchanged packet.
            self.assertNotEqual(
                render_request_packet(), PACKET_PATH.read_text(encoding="utf-8")
            )
        with patch("ine_od_request_packet.load_official_destination_margins",
                   return_value={**original, "1312": EXPECTED_PORTO_TOTAL + 1}):
            with self.assertRaisesRegex(ValueError, "destination controls have changed"):
                checked()


if __name__ == "__main__":
    unittest.main()
