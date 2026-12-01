"""Field parsers on strings in the shape Portal BASE publishes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import parse  # noqa: E402


class Fields(unittest.TestCase):
    def test_entity_and_tax_ids(self):
        self.assertEqual(parse.entity("504595067 - Município de Lisboa"), ("504595067", "Município de Lisboa"))
        raw = "509999999 - Alfa, Lda\n123456789 - 1 - Beta"
        self.assertEqual(parse.tax_ids(raw), ["509999999", "123456789"])
        self.assertEqual(parse.tax_ids(["509999999 - Alfa, Lda", "123456789 - Beta"]), ["509999999", "123456789"])
        self.assertEqual(parse.entity(None), (None, None))

    def test_bidders_and_cpv(self):
        self.assertEqual(parse.bidder_count("1 - A\n2 - B\n3 - C"), 3)
        self.assertIsNone(parse.bidder_count(""))
        self.assertEqual(parse.cpv("31720000-9 - Equipamento electromecânico"), "31720000")
        self.assertEqual(parse.cpv("45233140-2 - Obras rodoviárias | 45000000-7 - Obras"), "45233140")

    def test_procedures(self):
        cases = {
            "Ajuste Direto Regime Geral": "direct",
            "Ajuste direto simplificado": "direct_simplified",
            "Consulta Prévia": "consultation",
            "Consulta prévia simplificada": "consultation",
            "Concurso público": "open",
            "Concurso público simplificado": "open",
            "Concurso limitado por prévia qualificação": "restricted",
            "Ao abrigo de acordo-quadro (art.º 259.º)": "framework",
            "Procedimento de negociação": "negotiated",
            "": "unknown",
        }
        for raw, want in cases.items():
            self.assertEqual(parse.procedure(raw), want, raw)

    def test_families(self):
        self.assertEqual(parse.family("Aquisição de serviços"), "goods_services")
        self.assertEqual(parse.family("Aquisição de bens móveis\nLocação de bens móveis"), "goods_services")
        self.assertEqual(parse.family("Empreitadas de obras públicas"), "works")
        self.assertEqual(parse.family("Empreitadas de obras públicas\nAquisição de serviços"), "mixed")
        self.assertEqual(parse.family("Concessão de serviços públicos"), "other")

    def test_value_basis(self):
        d18 = "Artigo 20.º, n.º 1, alínea d) do Código dos Contratos Públicos"
        self.assertTrue(parse.value_based_direct(d18, "2018", "goods_services"))
        self.assertFalse(parse.value_based_direct("Artigo 24.º, n.º 1, alínea e) do CCP", "2018", "goods_services"))
        self.assertTrue(parse.value_based_direct("Artigo 19.º, alínea d) do CCP", "2018", "works"))
        self.assertTrue(parse.value_based_direct("Artigo 20.º, n.º 1, alínea a) do CCP", "2008", "goods_services"))
        self.assertFalse(parse.value_based_direct(d18, "2008", "goods_services"))
        self.assertIsNone(parse.value_based_direct(None, "2018", "goods_services"))

    def test_place_and_kinds(self):
        self.assertEqual(parse.district("Portugal, Braga, Barcelos"), "Braga")
        self.assertEqual(parse.municipality("Portugal, Braga, Barcelos"), "Barcelos")
        self.assertIsNone(parse.district("Espanha, Madrid"))
        self.assertEqual(parse.supplier_kind("212345678"), "person")
        self.assertEqual(parse.supplier_kind("509999999"), "company")
        self.assertTrue(parse.is_municipality("Município de Óbidos"))
        self.assertTrue(parse.is_municipality("Câmara Municipal de Lisboa"))
        self.assertFalse(parse.is_municipality("Junta de Freguesia de Arroios"))

    def test_codes(self):
        s = pd.Series(["b", "a", "b", "c"])
        self.assertEqual(parse.codes(s).tolist(), [0, 1, 0, 2])


if __name__ == "__main__":
    unittest.main()
