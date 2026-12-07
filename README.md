# Análise de sentimento em relatos sobre menopausa no Reddit

Material complementar do Trabalho de Conclusão de Curso **"Análise de sentimento em relatos sobre menopausa no Reddit"**, de Francisco Leonan Marques Santos Carneiro, apresentado ao Curso de Bacharelado em Ciência da Computação da Universidade Federal do Ceará (UFC), 2026. Orientação: Profa. Dra. Rossana Maria de Castro Andrade; coorientação: Prof. Dr. Evilásio Costa Junior.

O trabalho compara quatro abordagens de classificação de sentimento (VADER, RoBERTa, Claude Haiku 5.5 e Claude Sonnet 5.5) em 12.792 publicações do fórum r/Menopause, publicadas entre 1º de novembro de 2025 e 31 de outubro de 2026, e as avalia contra um padrão-ouro de 300 publicações anotadas por pessoas.

## O que está neste repositório

| Pasta | Conteúdo |
|---|---|
| `dados/rotulos_corpus.csv` | Uma linha por publicação do corpus (12.792), identificada por um código interno, com os rótulos e escores das quatro abordagens, os indicadores de caso difícil e de fora do tema, os domínios do MENQOL indicados pelos LLMs e os temas marcados pelo dicionário de sintomas |
| `dados/padrao_ouro.csv` | As 300 publicações do padrão-ouro: rótulo de referência, rótulos de cada anotador, casos marcados como difíceis, decisões tomadas em consenso e rótulos das quatro abordagens (incluindo a segunda rodada do Claude Haiku 5.5) |
| `llm/prompt_v1.md` | Instrução enviada aos LLMs (a parte entre `## System prompt` e `## User message` é a mensagem de sistema; SHA-256 dessa parte: `1492be1b1d742653e22fa9fc66a56ccd78c33f16a05fbc89b11cf10ec65a3294`) |
| `llm/config_*.json` | Parâmetros usados em cada modelo |
| `llm/lotes_enviados.jsonl` | Registro de cada lote enviado à Message Batches API da Anthropic: identificador do lote, modelo, parâmetros, hash da instrução e data |
| `codigo/` | Scripts usados na pesquisa (pré-processamento e baselines, amostragem para anotação, envio e download dos lotes, métricas, análises e verificação de deriva) |
| `resultados/` | Tabelas agregadas e figuras usadas no texto |

## O que não está e por quê

Para proteger as autoras das publicações, **não são redistribuídos** o texto das publicações, os nomes de usuária, os identificadores originais do Reddit nem as justificativas em texto livre geradas pelos LLMs, que podem parafrasear trechos dos relatos. Um trecho citado do Reddit pode ser localizado por buscadores e levar à autora (ver a Seção 4.7 do trabalho). Por isso, as publicações são identificadas apenas por um código interno (`P00001` a `P12792`) atribuído aleatoriamente.

Os scripts em `codigo/` foram mantidos como usados na pesquisa e leem os arquivos originais, com texto; eles documentam o procedimento, mas não rodam apenas com os dados deste repositório. As análises que dependem só dos rótulos (distribuições, concordância, métricas contra o padrão-ouro, sentimento por mês e por tema) podem ser refeitas a partir de `dados/`.

## Como recuperar o corpus

As publicações foram obtidas no espelho público Arctic Shift (https://github.com/ArthurHeitmann/arctic_shift), pelo serviço `posts/search`, com `subreddit=Menopause`, intervalo de `2025-11-01` a `2026-10-31`, lotes de 100 itens ordenados por data de criação e os campos `id, created_utc, title, selftext, link_flair_text, score, num_comments, author`. O pré-processamento remove duplicatas, publicações do robô de moderação, endereços web, textos com menos de cinco palavras e publicações cujo corpo foi removido ou apagado, o que leva às 12.792 publicações analisadas. Como o espelho depende do momento da captura, uma nova coleta pode diferir ligeiramente.

## Classificação pelos LLMs

- Modelos: `claude-haiku-5-5` e `claude-sonnet-5-5`, sem ajuste fino, via Message Batches API (cada publicação como uma requisição independente).
- `max_tokens` = 300; `effort` = medium. Os modelos da geração 5.5 não aceitam ajuste de temperatura.
- Raciocínio prévio: desativado no Claude Haiku 5.5; no Claude Sonnet 5.5 o parâmetro registrado é `thinking: between_tools` (ver `llm/config_sonnet-5-5.json` e `llm/lotes_enviados.jsonl`).
- Saída: objeto JSON com justificativa, rótulo, indicador de caso difícil, indicador de fora do tema e domínios do MENQOL.

## Ambiente

Python 3.10 em uma máquina virtual Ubuntu 22.04 com 2 núcleos e 4 GB de memória, sem placa de vídeo, executada sobre um notebook com processador Intel Core i5-13420H e Windows. Bibliotecas: pandas, NumPy, SciPy, scikit-learn, Matplotlib, wordcloud, vaderSentiment, ONNX Runtime e tokenizers (RoBERTa `cardiffnlp/twitter-roberta-base-sentiment-latest` em ONNX com quantização de 8 bits) e o SDK `anthropic`.

## Licença

Código sob a licença MIT (arquivo `LICENSE`). Dados e resultados sob a licença Creative Commons Atribuição 4.0 Internacional (CC BY 4.0).

## Como citar

CARNEIRO, F. L. M. S. **Análise de sentimento em relatos sobre menopausa no Reddit**. 2026. Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação) – Centro de Ciências, Universidade Federal do Ceará, Fortaleza, 2026.
