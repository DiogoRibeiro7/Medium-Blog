"""Render a review-only INE Census 2021 residential OD request packet.

The resulting Markdown contains official *destination* category margins plus
a human-reviewed request for an unpublished residence-origin cross-tabulation.
It does not send emails, access the network, infer OD flows or incur fees.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final, Sequence

from extract_commuting import municipality_codes_from_panel
from residential_od_intake import load_official_destination_margins

ROOT: Final[Path] = Path(__file__).resolve().parent
PACKET_PATH: Final[Path] = ROOT / "INE_OD_REQUEST_PACKET_PT.md"
EXPECTED_DESTINATIONS: Final[int] = 17
EXPECTED_AMP_TOTAL: Final[int] = 124_618
EXPECTED_PORTO_TOTAL: Final[int] = 15_724

PREFIX: Final[str] = "# Pedido de informação ao INE — mobilidade residencial entre municípios da AMP (Censos 2021)\n\n**Estado: RASCUNHO, NÃO ENVIADO.** Esta é uma consulta de viabilidade e condições de acesso, **não uma autorização para produzir ou cobrar um apuramento**. A assinatura, o contacto de resposta e qualquer vínculo institucional devem ser confirmados pelo investigador antes do envio.\n\n## Mensagem proposta para revisão\n\n**Destinatário:** info@ine.pt (canal publicado no portal gov.pt)\n\n**Assunto:** Pedido de informação sobre apuramento dos Censos 2021 — origens e destinos da mobilidade residencial na Área Metropolitana do Porto\n\nExmos. Senhores,\n\nEstou a desenvolver um estudo sobre a evolução dos custos da habitação e a mobilidade residencial nos 17 municípios da Área Metropolitana do Porto (AMP). Gostaria de saber se o INE pode disponibilizar um apuramento agregado e anonimizado com base na pergunta 10 do questionário individual dos Censos 2021, cruzando o município de residência em **31 de dezembro de 2019** com o município de residência habitual à data dos Censos (**19 de abril de 2021**).\n\nO universo pretendido é o de pessoas residentes em 2021 num dos 17 municípios da AMP, que já tinham nascido na data de referência anterior e que, em 31 de dezembro de 2019, residiam **noutro município português**. O apuramento não deve incluir mudanças dentro do mesmo município, residência anterior no estrangeiro nem movimentos pendulares para trabalho ou estudo.\n\nA primeira opção seria uma tabela de **17 municípios de destino × 18 origens**: os mesmos 17 municípios da AMP como origens individualizadas, mais uma categoria agregada para os municípios portugueses exteriores à AMP. A diagonal (mesmo município de origem e destino) seria um zero estrutural. Para este efeito, os municípios e os códigos territoriais constam do anexo abaixo.\n\nCaso não seja possível disponibilizar tal desagregação, solicito informação sobre uma alternativa menor: **17 destinos × 3 grupos de origem** — Porto; outros municípios da AMP (sempre excluindo o próprio município de destino); e restantes municípios de Portugal. Essa agregação permitiria apurar, pelo menos, as trocas residenciais entre o Porto e os restantes municípios da AMP sem revelar pares potencialmente sujeitos a confidencialidade.\n\nPara avaliar a comparabilidade, seria importante obter as datas de referência, a versão dos códigos geográficos, a unidade estatística (pessoas), as regras aplicadas a valores confidenciais, eventuais arredondamentos ou perturbações, e os termos de citação e reutilização. Os totais de controlo da categoria «proveniente de outro município» do indicador INE **0011631** são **15 724** para o Porto e **124 618** para o conjunto dos 17 municípios da AMP, conforme a documentação anexa.\n\nAgradeço que me informem da **existência e viabilidade** do apuramento, dos procedimentos de pedido, dos eventuais custos e da possibilidade de acesso sem encargos para investigação científica. Gostaria também de saber se as tabelas agregadas resultantes poderão ser reproduzidas num repositório público com citação adequada. **Não pretendo autorizar qualquer trabalho sujeito a pagamento sem conhecer previamente as condições e aprovar expressamente a proposta.**\n\nNão solicito microdados pessoais, moradas, identificadores individuais ou células que o INE considere não divulgáveis.\n\nCom os melhores cumprimentos,\n\n[Nome, contacto de resposta e eventual afiliação a confirmar]\n\n## Anexo técnico — destinos e totais oficiais de controlo\n\n**Fonte:** INE, Censos 2021, indicador 0011631, categoria 33 («proveniente de outro município»), 17 municípios da AMP. Os valores seguintes são **totais por município de destino**, não fluxos conhecidos de um município de origem para outro. A tabela é reproduzida do ficheiro oficial derivado com SHA-256 `5909719ee693fcfc5fd628acc4fd67e924dd90f1ebdee67cf998506b6fd6d866`, arquivado em `data/amp_census2021_municipal_residential_categories.csv`.\n\n| DICO do destino | Município de residência nos Censos 2021 | Pessoas anteriormente noutro município português |\n| --- | --- | ---: |\n"
SUFFIX: Final[str] = "\n**Controlo de agregação:** 17 destinos, soma **124 618**; Porto **15 724**; restantes 16 destinos **108 894**. Estes totais permitem verificar um eventual apuramento especial, mas **não revelam, por si sós, as origens dos movimentos**.\n\n**Formato sugerido do apuramento:** uma linha por origem e destino, com códigos oficiais, contagem de pessoas ou valor não divulgado (sem substituir supressão por zero), data de referência, versão geográfica e metadados sobre controlo de divulgação. Para a alternativa reduzida, as designações PORTO, OTHER_AMP e REST_PT são apenas grupos propostos pelo investigador, **não códigos oficiais do INE**.\n\n## Verificação e submissão\n\n- O texto foi preparado para revisão; **não foi submetido ao INE** e não implica pagamento.\n- Confirmar assinatura, contacto e eventuais condições académicas antes de enviar. Não alegar autorização institucional sem a ter.\n- Verificar se o INE indica disponibilidade e condições de licenciamento, qualidade e divulgação das células antes de incorporar qualquer tabela no estudo.\n- Se o INE não puder fornecer os dados, registar a indisponibilidade, sem inferir fluxos residenciais a partir de movimentos pendulares.\n- [Serviço público para pedidos de informação estatística ao INE](https://www.gov.pt/servicos/pedir-informacao-estatistica), atualizado em 2 de julho de 2026; o tarifário e o prazo para pedidos complexos carecem de confirmação no caso concreto.\n- [Censo 2021, indicador 0011631](https://www.ine.pt/xurl/indx/0011631/PT) — categorias por destino, **não** matriz de origens e destinos.\n\nO pacote é reproduzível localmente com `python ine_od_request_packet.py --check`. Essa verificação compara o texto com os 17 totais oficiais imutáveis arquivados; não faz nenhuma chamada de rede nem envia mensagens.\n"


def verified_destination_rows() -> list[tuple[str, str, int]]:
    """Read the exact 17 independently source-pinned 2021 municipal margins.

    A future directed OD release is not needed to establish these destination
    control totals; the existing loader rejects changed official CSV bytes.
    """
    names: dict[str, str] = municipality_codes_from_panel()
    counts: dict[str, int] = load_official_destination_margins()
    if (len(names) != EXPECTED_DESTINATIONS or set(names) != set(counts)
            or counts.get("1312") != EXPECTED_PORTO_TOTAL
            or sum(counts.values()) != EXPECTED_AMP_TOTAL):
        raise ValueError("INE request packet destination controls have changed")

    rows: list[tuple[str, str, int]] = []
    for code in sorted(names):
        name: str = names[code]
        count: int = counts[code]
        if (len(code) != 4 or not code.isdigit()
                or not isinstance(name, str) or not name.strip()
                or any(character in name for character in ("|", "\n", "\r"))
                or isinstance(count, bool) or not isinstance(count, int)
                or count < 0):
            raise ValueError(f"Invalid municipality or category count: {code}")
        rows.append((code, name, count))
    return rows


def render_request_packet() -> str:
    """Return deterministic PT-PT review text, not an outbound email action."""
    table: str = "".join(
        f"| {code} | {name} | {count} |\n"
        for code, name, count in verified_destination_rows()
    )
    return PREFIX + table + SUFFIX


def main(argv: Sequence[str] | None = None) -> None:
    """Check committed packet bytes, print a preview or write an explicit path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare against the committed packet")
    parser.add_argument("--output", type=Path, help="Write a review copy to this local path")
    args = parser.parse_args(argv)
    if args.check and args.output is not None:
        parser.error("--check and --output are mutually exclusive")
    content: str = render_request_packet()
    if args.check:
        if PACKET_PATH.read_text(encoding="utf-8") != content:
            raise ValueError("Tracked INE request packet differs from audited destination totals")
        print("Verified 17 INE destination totals and deterministic request packet")
    elif args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
