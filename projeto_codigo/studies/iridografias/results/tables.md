Média dos cinco classificadores (do pior ao melhor). Gerado por `summary_tables.py`.

### Acurácia: todas as fotos de cada conjunto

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

### Acurácia balanceada: só fotos de aspecto claro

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

### Acurácia: só mulheres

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

### Fotos classificadas no grupo certo, por aspecto (processáveis)

| Descritores | controle, foto escura (42 fotos) | controle, foto clara (31 fotos) | DM2, foto clara (64 fotos) |
|---|---|---|---|
| Eixo 1 · vascularização | **0,94** (0,87–1,00) | **0,14** (0,02–0,22) | **0,80** (0,62–0,92) |
| Eixo 2 · pupila e íris | **0,78** (0,69–0,90) | **0,51** (0,41–0,71) | **0,59** (0,48–0,66) |
| Eixo 3 · morfologia | **0,75** (0,63–0,82) | **0,36** (0,25–0,44) | **0,62** (0,53–0,72) |
| Baseline clássico | **0,94** (0,90–0,97) | **0,13** (0,04–0,18) | **0,76** (0,62–0,91) |
| Todos os descritores | **0,95** (0,92–0,98) | **0,11** (0,04–0,19) | **0,75** (0,59–0,90) |

### Fotos classificadas no grupo certo, por aspecto (curadas)

| Descritores | controle, foto escura (38 fotos) | controle, foto clara (17 fotos) | DM2, foto clara (40 fotos) |
|---|---|---|---|
| Eixo 1 · vascularização | **0,91** (0,85–0,97) | **0,10** (0,00–0,24) | **0,73** (0,59–0,84) |
| Eixo 2 · pupila e íris | **0,89** (0,84–0,95) | **0,44** (0,31–0,55) | **0,62** (0,51–0,72) |
| Eixo 3 · morfologia | **0,79** (0,71–0,85) | **0,35** (0,16–0,45) | **0,49** (0,41–0,59) |
| Baseline clássico | **0,92** (0,91–0,94) | **0,13** (0,06–0,24) | **0,75** (0,67–0,93) |
| Todos os descritores | **0,92** (0,90–0,94) | **0,12** (0,04–0,20) | **0,75** (0,60–0,91) |
