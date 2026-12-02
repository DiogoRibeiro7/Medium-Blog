"""Classification of legal bases, buyers and regimes, on strings as Portal BASE writes them."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import panel  # noqa: E402
import regimes  # noqa: E402


class Basis(unittest.TestCase):
    def kind(self, text, regime, family):
        return panel.basis_kind(*panel.basis_parts(text), regime, family)

    def test_2018_code(self):
        self.assertEqual(self.kind("Artigo 20.º, n.º 1, alínea d) do Código dos Contratos Públicos", "2018", "goods_services"), "value_direct")
        self.assertEqual(self.kind("Artigo 20.º, n.º 1, alínea c) do Código dos Contratos Públicos", "2018", "goods_services"), "value_consultation")
        self.assertEqual(self.kind("Artigo 19.º, alínea d) do Código dos Contratos Públicos", "2018", "works"), "value_direct")
        self.assertEqual(self.kind("Artigo 19.º, alínea b) do Código dos Contratos Públicos", "2018", "works"), "value_open_national")
        self.assertEqual(self.kind("Artigo 20.º, n.º 1, alínea a) do Código dos Contratos Públicos", "2018", "goods_services"), "value_open_eu")

    def test_2008_code(self):
        self.assertEqual(self.kind("Artigo 20.º, n.º 1, alínea a) do Código dos Contratos Públicos", "2008", "goods_services"), "value_direct")
        self.assertEqual(self.kind("Artigo 19.º, alínea a) do Código dos Contratos Públicos", "2008", "works"), "value_direct")

    def test_material_framework_other(self):
        self.assertEqual(self.kind("Artigo 24.º, n.º 1, alínea c) do Código dos Contratos Públicos", "2018", "goods_services"), "material")
        self.assertEqual(self.kind("Artigo 24.º, n.º 1, alínea e), subalínea ii) do Código dos Contratos Públicos", "2018", "works"), "material")
        self.assertEqual(self.kind("Artigo 259.º do Código dos Contratos Públicos", "2018", "goods_services"), "framework")
        self.assertEqual(self.kind("Artigo 20.º, n.º 4 do Código dos Contratos Públicos", "2018", "goods_services"), "other")
        self.assertEqual(self.kind("", "2018", "goods_services"), "other")
        # A works contract cited under the goods article is not a value-based award of either family.
        self.assertEqual(self.kind("Artigo 20.º, n.º 1, alínea d) do Código dos Contratos Públicos", "2018", "works"), "other")


class Buyers(unittest.TestCase):
    def test_kinds(self):
        cases = {
            "Município de Óbidos": "municipality",
            "Câmara Municipal de Lisboa": "municipality",
            "União das Freguesias de Cedofeita, Santo Ildefonso, Sé, Miragaia, São Nicolau e Vitória": "parish",
            "Junta de Freguesia de Arroios": "parish",
            "Serviços Municipalizados de Água e Saneamento de Almada": "municipal_other",
            "Unidade Local de Saúde de Santo António, E. P. E.": "health",
            "Hospital de Braga, E.P.E.": "health",
            "Universidade do Porto": "education",
            "Agrupamento de Escolas de Valongo": "education",
            "Infraestruturas de Portugal, S.A.": "other",
        }
        for name, want in cases.items():
            self.assertEqual(panel.buyer_kind(name), want, name)

    def test_municipality_key(self):
        self.assertEqual(panel.municipality_key("Município de Vila Nova de Gaia"), "vila nova de gaia")
        self.assertEqual(panel.municipality_key("Município da Praia da Vitória"), "praia da vitoria")
        self.assertEqual(panel.municipality_key("Município de Cuba - Câmara Municipal"), "cuba")

    def test_regime_labels(self):
        self.assertEqual(panel.regime_label("Código dos Contratos Públicos (DL 18/2008)"), "2008")
        self.assertEqual(panel.regime_label("Código dos Contratos Públicos (DL111-B/2017) e Lei n.º 30/2021, de 21.05"), "2018")
        self.assertEqual(panel.regime_label("Código dos Contratos Públicos, (DL n.º 177/2026, de 04/09)"), "2026")
        self.assertEqual(panel.regime_label("Decreto-Lei n.º 10-A/2020, de 13.03"), "other")

    def test_size_bands(self):
        self.assertEqual(panel.size_band(9_999), "under 10k")
        self.assertEqual(panel.size_band(10_000), "10k-25k")
        self.assertEqual(panel.size_band(150_000), "100k+")
        self.assertEqual(panel.size_band(float("nan")), "")


class Regimes(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(regimes.direct_award_limit(regimes.GOODS, "2008"), 75_000)
        self.assertEqual(regimes.direct_award_limit(regimes.GOODS, "2018"), 20_000)
        self.assertEqual(regimes.direct_award_limit(regimes.WORKS, "2018"), 30_000)
        self.assertEqual(regimes.direct_award_limit(regimes.GOODS, "2026"), 75_000)
        self.assertEqual(regimes.cumulative_cap(regimes.GOODS, "2018"), 20_000)
        with self.assertRaises(ValueError):
            regimes.cumulative_cap(regimes.GOODS, "2008")


if __name__ == "__main__":
    unittest.main()
