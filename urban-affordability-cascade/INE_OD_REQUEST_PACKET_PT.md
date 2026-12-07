# Pedido de informação ao INE — mobilidade residencial entre municípios da AMP (Censos 2021)

**Estado: RASCUNHO, NÃO ENVIADO.** Esta é uma consulta de viabilidade e condições de acesso, **não uma autorização para produzir ou cobrar um apuramento**. A assinatura, o contacto de resposta e qualquer vínculo institucional devem ser confirmados pelo investigador antes do envio.

## Mensagem proposta para revisão

**Destinatário:** info@ine.pt (canal publicado no portal gov.pt)

**Assunto:** Pedido de informação sobre apuramento dos Censos 2021 — origens e destinos da mobilidade residencial na Área Metropolitana do Porto

Exmos. Senhores,

Estou a desenvolver um estudo sobre a evolução dos custos da habitação e a mobilidade residencial nos 17 municípios da Área Metropolitana do Porto (AMP). Gostaria de saber se o INE pode disponibilizar um apuramento agregado e anonimizado com base na pergunta 10 do questionário individual dos Censos 2021, cruzando o município de residência em **31 de dezembro de 2019** com o município de residência habitual à data dos Censos (**19 de abril de 2021**).

O universo pretendido é o de pessoas residentes em 2021 num dos 17 municípios da AMP, que já tinham nascido na data de referência anterior e que, em 31 de dezembro de 2019, residiam **noutro município português**. O apuramento não deve incluir mudanças dentro do mesmo município, residência anterior no estrangeiro nem movimentos pendulares para trabalho ou estudo.

A primeira opção seria uma tabela de **17 municípios de destino × 18 origens**: os mesmos 17 municípios da AMP como origens individualizadas, mais uma categoria agregada para os municípios portugueses exteriores à AMP. A diagonal (mesmo município de origem e destino) seria um zero estrutural. Para este efeito, os municípios e os códigos territoriais constam do anexo abaixo.

Caso não seja possível disponibilizar tal desagregação, solicito informação sobre uma alternativa menor: **17 destinos × 3 grupos de origem** — Porto; outros municípios da AMP (sempre excluindo o próprio município de destino); e restantes municípios de Portugal. Essa agregação permitiria apurar, pelo menos, as trocas residenciais entre o Porto e os restantes municípios da AMP sem revelar pares potencialmente sujeitos a confidencialidade.

Para avaliar a comparabilidade, seria importante obter as datas de referência, a versão dos códigos geográficos, a unidade estatística (pessoas), as regras aplicadas a valores confidenciais, eventuais arredondamentos ou perturbações, e os termos de citação e reutilização. Os totais de controlo da categoria «proveniente de outro município» do indicador INE **0011631** são **15 724** para o Porto e **124 618** para o conjunto dos 17 municípios da AMP, conforme a documentação anexa.

Agradeço que me informem da **existência e viabilidade** do apuramento, dos procedimentos de pedido, dos eventuais custos e da possibilidade de acesso sem encargos para investigação científica. Gostaria também de saber se as tabelas agregadas resultantes poderão ser reproduzidas num repositório público com citação adequada. **Não pretendo autorizar qualquer trabalho sujeito a pagamento sem conhecer previamente as condições e aprovar expressamente a proposta.**

Não solicito microdados pessoais, moradas, identificadores individuais ou células que o INE considere não divulgáveis.

Com os melhores cumprimentos,

[Nome, contacto de resposta e eventual afiliação a confirmar]

## Anexo técnico — destinos e totais oficiais de controlo

**Fonte:** INE, Censos 2021, indicador 0011631, categoria 33 («proveniente de outro município»), 17 municípios da AMP. Os valores seguintes são **totais por município de destino**, não fluxos conhecidos de um município de origem para outro. A tabela é reproduzida do ficheiro oficial derivado com SHA-256 `5909719ee693fcfc5fd628acc4fd67e924dd90f1ebdee67cf998506b6fd6d866`, arquivado em `data/amp_census2021_municipal_residential_categories.csv`.

| DICO do destino | Município de residência nos Censos 2021 | Pessoas anteriormente noutro município português |
| --- | --- | ---: |
| 0104 | Arouca | 1447 |
| 0107 | Espinho | 3024 |
| 0109 | Santa Maria da Feira | 11247 |
| 0113 | Oliveira de Azeméis | 5704 |
| 0116 | São João da Madeira | 1874 |
| 0119 | Vale de Cambra | 2113 |
| 1304 | Gondomar | 9975 |
| 1306 | Maia | 10677 |
| 1308 | Matosinhos | 10869 |
| 1310 | Paredes | 6886 |
| 1312 | Porto | 15724 |
| 1313 | Póvoa de Varzim | 4415 |
| 1314 | Santo Tirso | 5557 |
| 1315 | Valongo | 7530 |
| 1316 | Vila do Conde | 5930 |
| 1317 | Vila Nova de Gaia | 18516 |
| 1318 | Trofa | 3130 |

**Controlo de agregação:** 17 destinos, soma **124 618**; Porto **15 724**; restantes 16 destinos **108 894**. Estes totais permitem verificar um eventual apuramento especial, mas **não revelam, por si sós, as origens dos movimentos**.

**Formato sugerido do apuramento:** uma linha por origem e destino, com códigos oficiais, contagem de pessoas ou valor não divulgado (sem substituir supressão por zero), data de referência, versão geográfica e metadados sobre controlo de divulgação. Para a alternativa reduzida, as designações PORTO, OTHER_AMP e REST_PT são apenas grupos propostos pelo investigador, **não códigos oficiais do INE**.

## Verificação e submissão

- O texto foi preparado para revisão; **não foi submetido ao INE** e não implica pagamento.
- Confirmar assinatura, contacto e eventuais condições académicas antes de enviar. Não alegar autorização institucional sem a ter.
- Verificar se o INE indica disponibilidade e condições de licenciamento, qualidade e divulgação das células antes de incorporar qualquer tabela no estudo.
- Se o INE não puder fornecer os dados, registar a indisponibilidade, sem inferir fluxos residenciais a partir de movimentos pendulares.
- [Serviço público para pedidos de informação estatística ao INE](https://www.gov.pt/servicos/pedir-informacao-estatistica), atualizado em 2 de julho de 2026; o tarifário e o prazo para pedidos complexos carecem de confirmação no caso concreto.
- [Censo 2021, indicador 0011631](https://www.ine.pt/xurl/indx/0011631/PT) — categorias por destino, **não** matriz de origens e destinos.

O pacote é reproduzível localmente com `python ine_od_request_packet.py --check`. Essa verificação compara o texto com os 17 totais oficiais imutáveis arquivados; não faz nenhuma chamada de rede nem envia mensagens.
