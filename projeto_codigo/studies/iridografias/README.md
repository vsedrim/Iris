# Fotografias de iridologia: testes, curadoria e controles

Estudo do PGC III sobre o conjunto de 210 fotografias cedido por um iridólogo ao orientador em
dezembro de 2026. Ele responde a duas perguntas:

1. que resultados o software obtém nessas fotos e, se forem ruins, se o problema está na qualidade
   das fotos;
2. se é possível fazer uma curadoria que escolha as fotos que atendem aos requisitos do software.

![Quatro números do estudo](figures/fig0_resumo.png)

| Pergunta | O que foi medido |
|---|---|
| O software como estava funciona nessas fotos? | Não. Ele aprovava 192 das 210 fotos, mas marcava outra coisa: nas 157 em que dá para comparar, só 2 coincidem com os círculos do segmentador novo, e em 147 um dos círculos difere em mais de 25% do raio da íris. |
| O problema é a qualidade das fotos? | Só em parte. O que derrubava o software era o tipo de câmera (o reflexo do anel de LED em cima da pupila), e o segmentador novo foi escrito para ela. Numa leitura por IA dos círculos, feita às cegas, não se viu erro em 132 das 139 fotos que ele aprova. Essa leitura aponta a maior parte dos erros de pupila plantados de propósito (10 de 12), mas menos da metade dos erros no contorno da íris (11 de 24). Pela regra fixada antes, isso não valida a segmentação: o número é uma contagem de fotos sem erro visto, não uma taxa de acerto, e nenhuma pessoa revisou as fotos (Seção 3). A qualidade propriamente dita (clarão, pouco contraste, íris cortada) é o que a curadoria mede. |
| É possível fazer a curadoria? | Sim, e ela ficou automática (`iris-dm2 curate`): 97 das 210 fotos (46%), de 75 das 101 pessoas, atendem a todos os requisitos. Cada foto excluída sai com o motivo. |
| Dá para separar DM2 de controle com essas fotos? | Não com o que esta base permite concluir. Os descritores da íris ficam entre 0,58 e 0,70 de acurácia, mas um modelo que só vê a exposição da foto chega a 0,72–0,75, e a regra “foto clara = DM2” acerta 0,76–0,80. Entre fotos de mesmo aspecto, a acurácia balanceada fica em torno do acaso (0,43 a 0,51). A acurácia mede como cada grupo foi fotografado, não a íris. |

O estudo não valida a iridologia e nenhum número daqui serve para diagnóstico. Fotografias,
manifestos e predições por amostra não são versionados; aqui ficam só contagens e médias.

## 1. O que chegou

210 arquivos JPEG de 2560 × 1920 pixels, sem metadados EXIF, em 105 pastas com duas fotos cada
(olho esquerdo e olho direito). Duas planilhas informam o número da pasta, o sexo e, no grupo de
diabetes, o tipo. Não há idade, data da foto, nem a origem do diagnóstico.

| | Controle | DM2 relatado |
|---|---|---|
| Pastas | 61 | 44 |
| Fotografias | 122 | 88 |
| Arquivos repetidos | 0 | 7 |
| Pessoas distintas, depois de unir as pastas que compartilham arquivo | 61 | 40 |
| Mulheres / homens (planilhas) | 32 / 29 | 44 / 0 |

Três fatos da base condicionam tudo o que vem depois:

- **Sete arquivos são idênticos, byte a byte, a um arquivo guardado em outra pasta**, todos no
  grupo DM2: três pastas são cópia integral de outra e uma quarta repete um olho. Sem tratamento, a
  mesma imagem cairia no treino e no teste. O manifesto do estudo dá o mesmo `person_id` às pastas
  que compartilham arquivo, e o pacote exclui a cópia e a conta.
- **Todas as participantes do grupo DM2 são mulheres.** No controle há mulheres e homens.
- **O rótulo é o da planilha do iridólogo**, sem origem clínica informada. Por isso o manifesto
  registra `diagnosis_verified=false` e o texto fala em “DM2 relatado”.

## 2. O teste com o software como estava

O segmentador do commit `0efbcc8` foi aplicado às 210 fotos sem nenhuma mudança
(`measure_committed_segmenter.py`). Ele devolveu círculos para todas e aprovou 192 no seu controle
de qualidade. Em 157 dessas a comparação é possível, porque a leitura da Seção 3 não viu erro nos
círculos do segmentador novo. Os dois segmentadores coincidem em 2 delas, e a pupila coincide em 14.
Em 147, um dos círculos do segmentador anterior difere em mais de 25% do raio da íris, tamanho de
erro que essa leitura enxerga na pupila e, em três de cada quatro casos, no contorno da íris.

Numa amostra aleatória de 12 dessas 157 fotos, olhada com os círculos desenhados (também por IA),
10 tinham círculos pequenos sobre um pedaço da pupila ou da borda dela, muitas vezes no ponto em
que o reflexo do anel a cruza; uma tinha a pupila marcada e o círculo da íris sobre o colarete; e
uma tinha a pupila e a íris marcadas. Nesses círculos pequenos, a faixa normalizada não contém a
íris, ou contém só a parte interna dela. Classificar essas faixas não testaria nada, então nenhuma
avaliação de classificação foi feita com esse segmentador.

## 3. Por que falhava e o que mudou

As fotos vêm de uma câmera de iridologia com anel de LED. Quatro propriedades delas quebravam as
premissas do segmentador anterior (pupila = região escura mais central; íris = contorno fechado em
volta):

- o reflexo do anel é uma circunferência fina e brilhante, de raio parecido com o da pupila, que
  cruza a borda dela;
- dentro do anel há um véu azulado que clareia a pupila, de modo que ela deixa de ser a região mais
  escura da foto;
- é comum haver clarão de um lado do olho e sombra do outro, e o limbo só tem contraste de um lado;
- o raio da íris vai de 0,26 a 0,38 da largura da foto (5º ao 95º percentil), e ela muitas vezes
  está descentrada ou cortada pelo quadro.

![Como o novo segmentador lê uma foto](figures/fig1_ilustracao_segmentacao.png)

O segmentador novo (`iris_dm2.segmentation`) mascara os reflexos antes de qualquer medida, procura
a pupila pelo canal vermelho (através do véu ela continua menos vermelha do que a íris), ancora o
limbo na pupila e aceita que ele apareça de um lado só. A descrição completa está em
[`docs/METHODOLOGY.md`](../../docs/METHODOLOGY.md). Para esta câmera, o raio esperado da íris foi
informado como 0,25 a 0,42 do lado maior (`--iris-radius-range 0.25 0.42`).

![Segmentação antes e depois](figures/fig2_segmentacao_antes_depois.png)

| Fotos sem erro visto na leitura por IA dos círculos | Controle | DM2 relatado | Total |
|---|---|---|---|
| Nas 210 fotos, antes do controle de qualidade | 91 de 122 | 82 de 88 | 173 de 210 |
| Nas aprovadas pelo controle de qualidade (“processáveis”) | 67 de 73 | 65 de 66 | 132 de 139 |
| Nas aprovadas em todos os requisitos (“curadas”) | 49 de 55 | 41 de 42 | 90 de 97 |

Esses números contam as fotos em que a leitura não viu erro. Eles não são taxas de acerto, pelo
que segue.

### Como a conferência foi feita, e o que ela não é

Toda a conferência da segmentação é leitura por IA (GitHub Copilot) de folhas em que os círculos
aparecem desenhados sobre as fotos. As folhas ficam fora do repositório. Não há anotação de
especialista, e nenhuma pessoa revisou as fotos.

Para medir quanto essa leitura enxerga, ela foi refeita às cegas com `visual_review.py`. Os quadros
aparecem em ordem aleatória, com código anônimo e sem o grupo. Entre eles há cópias de fotos em que
um dos círculos foi deslocado ou redimensionado de propósito, em 15% ou em 25% do raio da íris, e
o leitor não sabe quais são. A fração desses erros plantados que ele aponta, indicando o círculo
alterado, é a sensibilidade medida da leitura. A regra, escrita antes da leitura ampliada, pedia
75% em cada círculo para que os vereditos valessem como conferência.

| Leitura | Fotos lidas | Sem erro visto | Erros plantados apontados na pupila | No contorno da íris |
|---|---|---|---|---|
| Primeira conferência, foto inteira, sem erros plantados | 210 | 177 | não medido | não medido |
| Releitura às cegas, foto inteira | 210 | 168 | 12 de 16 | 3 de 16 |
| Releitura às cegas, foto inteira, por subagentes de IA em contexto separado (amostra) | 58 | 41 | 5 de 6 | 4 de 8 |
| Releitura às cegas, ampliada em torno da íris | 210 | 173 | 10 de 12 | 11 de 24 |
| Releitura às cegas, ampliada, por subagentes de IA em contexto separado (amostra) | 63 | 53 | 3 de 3 | 1 de 6 |

Na leitura ampliada, a pupila passou do mínimo: foram apontados os 6 erros de 25% e 4 dos 6 de
15%. O contorno da íris não passou. A leitura apontou 2 dos 12 erros de 15% e 9 dos 12 de 25%
(6 dos 12 erros de raio e 5 dos 12 de centro). Na maioria das fotos as pálpebras cobrem o alto e o
baixo da íris, de modo que o contorno só pode ser julgado pelos arcos laterais. Nenhuma das
leituras chegou a 75% no contorno.

O que isso permite dizer:

- A regra não foi cumprida, então a leitura por IA **não valida** a segmentação. O critério do
  estudo, centro e raio da pupila e da íris a até 10% do raio da íris, não está conferido.
- Uma foto sem erro visto ainda pode ter erro. Pelas contagens acima, um erro de 15% no contorno
  da íris passa quase sempre e um de 25%, uma vez em quatro; na pupila, passa um em cada três erros
  de 15%. São frações de 6 a 12 casos, portanto grosseiras.
- As três leituras completas concordam, duas a duas, em 89% a 91% das fotos (kappa de 0,62 a
  0,70). Em 155 das 210 fotos nenhuma delas viu erro (122 das processáveis e 84 das curadas).
- A leitura ampliada marcou 31 das 122 fotos de controle e 6 das 88 de DM2 relatado, por erro
  visto ou por não dar para julgar. Os dois grupos não foram fotografados do mesmo jeito
  (Seção 6), e a diferença aparece também aqui.

A referência usada nas auditorias são os círculos do segmentador novo nas 173 fotos em que a
leitura ampliada não viu erro. Para o segmentador novo, portanto, a auditoria só repete essa
leitura. O que ela acrescenta é a comparação com o segmentador anterior (Seção 2).

Falta a revisão por uma pessoa. As folhas saem de um comando (Seção 10), e a mesma pontuação mede
a sensibilidade de quem as ler.

## 4. Curadoria: quais fotos atendem aos requisitos do software

`iris-dm2 curate` mede cada foto e decide com requisitos fixos, que leem só a fotografia e nunca o
rótulo. Os limites foram fixados antes de qualquer avaliação de classificação e não foram
ajustados depois.

| Requisito | Limite |
|---|---|
| Pupila e íris localizadas com contraste suficiente | qualidade ≥ 0,30 |
| Íris enquadrada | ≥ 95% da área dentro da foto |
| Anel da íris sem clarão | ≤ 20% do anel com os três canais ≥ 200 |
| Anel da íris sem reflexo | ≤ 25% do anel sob reflexo |
| Borda da pupila visível | lida em ≥ 60% das direções |
| Borda da íris visível | lida em ≥ 50% das direções laterais |
| Arquivo único | SHA-256 não repetido |

![Funil da curadoria](figures/fig3_funil_curadoria.png)

Ficam 97 fotos, de 75 pessoas (43 de controle e 32 de DM2 relatado); 22 pessoas ficam com os dois
olhos. A retenção é parecida nos dois grupos (55 de 122 fotos de controle, 42 de 88 de DM2), mas
os motivos de exclusão não são:

![Motivos de exclusão](figures/fig4_motivos_exclusao.png)

A curadoria escolhe fotos em que o software enxerga a íris. Ela não corrige a forma como cada
grupo foi fotografado, e a Seção 6 mostra que isso pesa mais do que a nitidez.

## 5. Classificação DM2 relatado × controle

Protocolo do PGC sem mudança: cinco classificadores, os três eixos do projeto mais o baseline
clássico, validação cruzada estratificada e agrupada por pessoa, 5 *folds* × 3 sementes. Dois
conjuntos: as fotos **processáveis** (o que `preprocess` aprova sozinho: 139 fotos, 85 pessoas) e
as **curadas** (97 fotos, 75 pessoas).

![Acurácia por eixo e por classificador](figures/fig5_classificacao.png)

Média dos cinco classificadores e, entre parênteses, do pior ao melhor:

| Descritores | Processáveis (73 controle + 66 DM2) | Curadas (55 controle + 42 DM2) |
|---|---|---|
| Eixo 1 · vascularização | **0,68** (0,61–0,72) | **0,68** (0,62–0,73) |
| Eixo 2 · pupila e íris | **0,63** (0,58–0,67) | **0,69** (0,65–0,71) |
| Eixo 3 · morfologia | **0,60** (0,54–0,63) | **0,58** (0,55–0,62) |
| Baseline clássico | **0,67** (0,62–0,71) | **0,70** (0,65–0,76) |
| Todos os descritores | **0,66** (0,61–0,71) | **0,69** (0,62–0,75) |
| Controle · só a exposição da foto | **0,72** (0,62–0,78) | **0,75** (0,64–0,82) |
| Controle · só o fundo (fora da íris) | **0,72** (0,64–0,76) | **0,72** (0,61–0,77) |
| Controle · só a cor da pupila | **0,71** (0,70–0,73) | **0,73** (0,73–0,74) |
| Regra “foto clara = DM2” (sem treino) | **0,76** | **0,80** |
| Responder sempre a classe majoritária | 0,53 | 0,57 |

A melhor combinação isolada é o baseline clássico com SVM nas fotos curadas: 0,76 ± 0,11 entre
*folds*, com intervalo de 95% de 0,66 a 0,84 quando as pessoas são reamostradas. Nas processáveis é
o eixo vascular com AdaBoost: 0,72 ± 0,08 (0,63 a 0,81). Escurecer, clarear ou mudar o contraste das
fotos de teste altera a acurácia média em 0 a −3 pontos percentuais; a maior queda de uma combinação
é de 15 pontos, ao escurecer.

As linhas de controle e a regra de uma linha são o motivo de a tabela não poder ser lida sozinha:
descritores que não contêm tecido da íris acertam tanto quanto os descritores da íris, ou mais.

## 6. De onde vem essa acurácia

### Os dois grupos não foram fotografados do mesmo jeito

![Aspecto das fotos por grupo](figures/fig7_aquisicao_por_grupo.png)

O brilho médio da foto inteira é 131 ± 27 nas fotos de controle e 160 ± 10 nas de DM2 relatado, e
sozinho separa os grupos com AUC de 0,77 (0,83 nas curadas). As fotos se dividem em dois aspectos,
“escuro” e “claro”, separados aqui pelo limiar de Otsu sobre o brilho, sem usar o rótulo. Das 139
processáveis, o aspecto escuro tem 42 fotos de controle e 2 de DM2; o claro tem 31 de controle e
64 de DM2. Como o fundo (pele e esclera, fora da íris) classifica tão bem quanto a foto inteira, o
aspecto é uma propriedade da aquisição e não do olho, compatível com sessões ou ajustes de câmera
diferentes.

### O classificador acompanha o aspecto da foto

![Acerto por aspecto da foto](figures/fig8_aspecto_da_foto.png)

Barra = média dos cinco classificadores; traço = do pior ao melhor. Com os descritores de textura
e cor (eixo vascular, baseline e todos juntos), cerca de 9 em cada 10 fotos claras de controle são
classificadas como DM2. Os eixos de geometria e morfologia dependem menos do aspecto e também
acertam menos.

| Descritores | controle, foto escura (42 fotos) | controle, foto clara (31 fotos) | DM2, foto clara (64 fotos) |
|---|---|---|---|
| Eixo 1 · vascularização | **0,94** (0,87–1,00) | **0,14** (0,02–0,22) | **0,80** (0,62–0,92) |
| Eixo 2 · pupila e íris | **0,78** (0,69–0,90) | **0,51** (0,41–0,71) | **0,59** (0,48–0,66) |
| Eixo 3 · morfologia | **0,75** (0,63–0,82) | **0,36** (0,25–0,44) | **0,62** (0,53–0,72) |
| Baseline clássico | **0,94** (0,90–0,97) | **0,13** (0,04–0,18) | **0,76** (0,62–0,91) |
| Todos os descritores | **0,95** (0,92–0,98) | **0,11** (0,04–0,19) | **0,75** (0,59–0,90) |

### Com fotos de mesmo aspecto, a separação desaparece

![Descritores da íris e controles](figures/fig6_controles_processable.png)

Repetindo a avaliação só com as fotos claras, em que os dois grupos têm o mesmo aspecto, todos os
conjuntos ficam abaixo de responder sempre “DM2”. Como ali há duas fotos de DM2 para cada uma de
controle, a medida justa é a acurácia balanceada (média de sensibilidade e especificidade; 0,50 é
o acaso):

| Descritores | Processáveis (31 controle + 64 DM2) | Curadas (17 controle + 40 DM2) |
|---|---|---|
| Eixo 1 · vascularização | **0,44** (0,34–0,50) | **0,43** (0,41–0,46) |
| Eixo 2 · pupila e íris | **0,51** (0,47–0,59) | **0,48** (0,41–0,55) |
| Eixo 3 · morfologia | **0,49** (0,46–0,57) | **0,50** (0,46–0,53) |
| Baseline clássico | **0,44** (0,39–0,51) | **0,44** (0,37–0,49) |
| Todos os descritores | **0,44** (0,39–0,50) | **0,44** (0,35–0,54) |
| Controle · só a exposição da foto | **0,43** (0,39–0,49) | **0,38** (0,30–0,47) |
| Controle · só o fundo (fora da íris) | **0,50** (0,48–0,52) | **0,42** (0,38–0,48) |
| Controle · só a cor da pupila | **0,53** (0,49–0,60) | **0,49** (0,41–0,52) |

A amostra é pequena (18 pessoas de controle nas processáveis, 15 nas curadas), então isso não
prova que não exista sinal na íris. Mostra que esta base não tem como exibi-lo.

### Só mulheres

Como não há homens no grupo DM2, a avaliação foi repetida só com mulheres. O quadro é o mesmo: os
controles sem íris ficam no nível dos descritores da íris ou acima.

| Descritores | Processáveis (33 controle + 66 DM2) | Curadas (26 controle + 42 DM2) |
|---|---|---|
| Eixo 1 · vascularização | **0,71** (0,65–0,75) | **0,72** (0,66–0,78) |
| Eixo 2 · pupila e íris | **0,71** (0,68–0,73) | **0,72** (0,67–0,75) |
| Eixo 3 · morfologia | **0,67** (0,61–0,73) | **0,62** (0,57–0,65) |
| Baseline clássico | **0,75** (0,72–0,79) | **0,76** (0,70–0,79) |
| Todos os descritores | **0,75** (0,73–0,78) | **0,75** (0,72–0,78) |
| Controle · só a exposição da foto | **0,80** (0,73–0,84) | **0,80** (0,73–0,85) |
| Controle · só o fundo (fora da íris) | **0,77** (0,68–0,81) | **0,76** (0,68–0,80) |
| Controle · só a cor da pupila | **0,74** (0,70–0,79) | **0,76** (0,71–0,79) |
| Responder sempre a classe majoritária | 0,67 | 0,62 |

A figura equivalente para as fotos curadas é
[`fig6_controles_curated.png`](figures/fig6_controles_curated.png).

## 7. O segmentador novo em outra base

Para saber se o segmentador serve fora desta câmera, ele foi aplicado, com a faixa de raio padrão,
às 323 fotos originais da base Farabi, que têm uma referência de geometria independente (a mesma
usada na IC2). Ele acerta os quatro critérios em 226 das 319 fotos com referência (71%) e em 214
das 246 fotos aprovadas que têm referência (87%). O localizador da IC2, feito para aquelas fotos,
acerta 87% e 97%. O segmentador novo foi feito para a câmera de anel de LED e não substitui o da IC2 nas
fotos da base Farabi.

## 8. Limites

- A conferência da segmentação é leitura por IA, sem anotação de especialista e sem revisão por
  uma pessoa. Medida com erros plantados, ela não valida o contorno da íris (Seção 3). As faixas
  normalizadas e os descritores dependem desse contorno: onde ele estiver errado, os descritores
  “da íris” medem em parte outra coisa.
- O diagnóstico não foi verificado, não há idade nem data, e o grupo DM2 não tem homens.
- 139 fotos de 85 pessoas e 97 fotos de 75 pessoas são amostras pequenas; os intervalos por pessoa
  têm perto de 20 pontos de largura.
- Os divisores da qualidade e a faixa de raio da íris foram escolhidos olhando estas mesmas 210
  fotos. Os requisitos da curadoria não usam o rótulo, mas selecionam condições de aquisição, e
  essas diferem entre os grupos.
- Com o limbo visível de um lado só, o centro e o raio da íris ficam menos determinados, e a razão
  entre pupila e íris do Eixo 2 herda essa incerteza.
- Nos controles com 3 a 8 descritores, o MLP do pacote para no limite de 600 iterações em muitos
  ajustes (em todos, nas fotos processáveis); os outros quatro classificadores não dependem disso.
  A contagem está nos arquivos `controls_*.json`.
- Só foram usados os métodos clássicos do PGC. Redes profundas pertencem à IC2.

## 9. O que pedir para uma próxima coleta

1. Fotografar os dois grupos na mesma sessão ou com o mesmo ajuste de câmera e de iluminação, e
   registrar a sessão de cada foto.
2. Confirmar se as pastas com arquivos idênticos são a mesma pessoa.
3. Informar idade e sexo, incluir homens com DM2 ou parear os controles.
4. Informar a origem do diagnóstico (exame e data) e, se possível, o tempo de doença.
5. Enquadrar a íris inteira, sem clarão sobre ela, e manter os metadados EXIF.

## 10. Como reproduzir

As fotos ficam fora do repositório. `<dados>` é a pasta recebida e `<s>` uma pasta local de
trabalho. Os comandos partem de `projeto_codigo`, com o ambiente do
[`README`](../../README.md) ativo.

```powershell
# Manifesto (une pastas com arquivo idêntico) e contagens
python studies\iridografias\build_manifest.py --dataset-root <dados> --output <s>\manifest.csv `
  --summary studies\iridografias\results\dataset_summary.json

# Software como estava
python studies\iridografias\measure_committed_segmenter.py --manifest <s>\manifest.csv `
  --commit 0efbcc8 --output <s>\committed\segmentation.csv

# Curadoria e preparação
python -m iris_dm2 curate --manifest <s>\manifest.csv --output <s>\curation `
  --iris-radius-range 0.25 0.42 --workers 6
python -m iris_dm2 preprocess --manifest <s>\manifest.csv --output <s>\all\prepared `
  --iris-radius-range 0.25 0.42

# Descritores e avaliação das fotos processáveis
python -m iris_dm2 extract --dataset <s>\all\prepared\dataset.npz --output <s>\all\features `
  --feature-groups classic vascular morphology geometry `
  --variants original brightness_low brightness_high contrast_low contrast_high
python -m iris_dm2 evaluate --dataset <s>\all\prepared\dataset.npz --features <s>\all\features `
  --output <s>\all\results --feature-sets classic vascular morphology geometry all `
  --variants original brightness_low brightness_high contrast_low contrast_high `
  --seeds 42 123 2025 --folds 5 --allow-unverified-labels

# Fotos curadas: mesmo conjunto preparado, só as linhas de curated_manifest.csv
python studies\iridografias\subset_prepared.py --dataset <s>\all\prepared\dataset.npz `
  --features <s>\all\features --manifest <s>\curation\curated_manifest.csv --output <s>\curated
python -m iris_dm2 evaluate --dataset <s>\curated\dataset.npz --features <s>\curated\features `
  --output <s>\curated\results --feature-sets classic vascular morphology geometry all `
  --variants original brightness_low brightness_high contrast_low contrast_high `
  --seeds 42 123 2025 --folds 5 --allow-unverified-labels

# Agregados, controles, tabelas e figuras (repetir os dois primeiros com "curated")
python studies\iridografias\summarize_evaluation.py --results <s>\all\results `
  --name processable --output-dir studies\iridografias\results
python studies\iridografias\acquisition_controls.py --dataset <s>\all\prepared\dataset.npz `
  --segmentation <s>\all\prepared\segmentation.csv --features <s>\all\features `
  --sex <s>\sex.csv --predictions <s>\all\results\predictions.csv `
  --output studies\iridografias\results\controls_processable.json
python studies\iridografias\summary_tables.py
python studies\iridografias\make_figures.py
```

Dois arquivos locais não saem de nenhum comando acima, porque dependem das planilhas ou da leitura
dos círculos: `sex.csv` (colunas `sample_id` e `sex`, com `F` ou `M`, copiado das planilhas) e
`reference_geometry.csv` (colunas `sample_id`, `pupil_x`, `pupil_y`, `pupil_radius`, `iris_x`,
`iris_y`, `iris_radius`, com os círculos das fotos em que a leitura não viu erro). As auditorias
usam o segundo:

```powershell
python studies\iridografias\audit_segmentation.py --measured <s>\all\prepared\segmentation.csv `
  --reference <s>\reference_geometry.csv --manifest <s>\manifest.csv `
  --output studies\iridografias\results\segmentation_audit_current.json
```

A leitura dos círculos, por IA ou por uma pessoa, usa `visual_review.py`. O primeiro comando
desenha as folhas e guarda a chave; os erros plantados entram só nas fotos de `--reference`,
aquelas em que uma leitura anterior não viu erro. O
leitor preenche `answers_template.csv` com `ok`, `pupil`, `limbus`, `both` ou `unsure` em cada
quadro, sem ver a chave, e o segundo comando conta. Folhas, chave e respostas ficam fora do
repositório. O arquivo publicado junta as quatro leituras às cegas (`--key` e `--answers`
repetidos, um par por leitor) e a primeira conferência (`--first-pass`).

```powershell
# 210 fotos mais 36 cópias com um círculo alterado, ampliadas em torno da íris
python studies\iridografias\visual_review.py sheets --manifest <s>\manifest.csv `
  --circles <s>\curation\quality.csv --reference <s>\reference_geometry.csv `
  --reader Z --seed 31 --planted 36 --zoom 1.45 --tile 512 512 --jpeg 85 `
  --planted-kinds limbus_radius limbus_centre limbus_radius limbus_centre pupil_radius pupil_centre `
  --output <s>\folhas --key <s>\chaves\reader_z.csv

python studies\iridografias\visual_review.py score --key <s>\chaves\reader_z.csv `
  --answers <s>\folhas\answers_template.csv --manifest <s>\manifest.csv `
  --subset processable <s>\all\prepared\segmentation.csv accepted `
  --subset curated <s>\curation\quality.csv usable `
  --output studies\iridografias\results\visual_check_review.json
```

## Arquivos

| Arquivo em `results/` | Conteúdo |
|---|---|
| `dataset_summary.json` | Contagens do que chegou, arquivos repetidos e pastas unidas |
| `segmentation_audit_committed.json`, `_current.json`, `_curated.json` | Concordância com os círculos em que a leitura não viu erro: segmentador anterior, novo com o controle de qualidade, novo com todos os requisitos |
| `visual_check_review.json` | Leituras dos círculos: erros plantados apontados, fotos sem erro visto por grupo e por conjunto, concordância entre leituras |
| `farabi_segmentation_audit.json` | O segmentador novo na base Farabi |
| `curation_summary.json` | Requisitos, limites e contagens da curadoria por grupo |
| `processable_*`, `curated_*` | Métricas por modelo, conjunto de descritores e variante fotométrica; intervalos por pessoa |
| `controls_processable.json`, `controls_curated.json` | Controles sem íris, aspecto da foto, só fotos claras, só mulheres |
| `summary_tables.json`, `tables.md` | Os números citados neste texto |
