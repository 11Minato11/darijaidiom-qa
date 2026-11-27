# S5 : évaluation manuelle du générateur (Qwen2.5-0.5B, prompt v2)

**Annotateur :** Claude (Opus 5.5), 26/11/2026, en suivant ces consignes. À relire par un humain (idéalement un locuteur natif) avant de citer les chiffres.

60 réponses annotées à la main (tirées au hasard dans le test, 10 par type de demande ; annotation à l'aveugle : l'origine de la réponse n'était pas visible). Entre crochets : intervalle de confiance à 95 % (Wilson).

## Résultat global

| Correcte (stricte) | Correcte ou partielle | Invente | Répond à la demande | Français correct |
|---|---|---|---|---|
| 72 % (43/60) [59–81] | 83 % (50/60) [72–91] | 18 % (11/60) [11–30] | 97 % (58/60) [89–99] | 92 % (55/60) [82–96] |

## Par origine de la réponse

| Groupe | Correcte (stricte) | Correcte ou partielle | Invente | Répond à la demande | Français correct |
|---|---|---|---|---|---|
| remplacée par le garde-fou | 100 % (4/4) [51–100] | 100 % (4/4) [51–100] | 0 % (0/4) [0–49] | 100 % (4/4) [51–100] | 100 % (4/4) [51–100] |
| info absente : réponse du code | 100 % (11/11) [74–100] | 100 % (11/11) [74–100] | 0 % (0/11) [0–26] | 100 % (11/11) [74–100] | 100 % (11/11) [74–100] |
| écrite par le SLM | 62 % (28/45) [48–75] | 78 % (35/45) [64–87] | 24 % (11/45) [14–39] | 96 % (43/45) [85–99] | 89 % (40/45) [77–95] |

## Par type de demande

| Groupe | Correcte (stricte) | Correcte ou partielle | Invente | Répond à la demande | Français correct |
|---|---|---|---|---|---|
| équivalent | 100 % (10/10) [72–100] | 100 % (10/10) [72–100] | 0 % (0/10) [0–28] | 100 % (10/10) [72–100] | 100 % (10/10) [72–100] |
| exemple | 80 % (8/10) [49–94] | 100 % (10/10) [72–100] | 10 % (1/10) [2–40] | 90 % (9/10) [60–98] | 90 % (9/10) [60–98] |
| générique | 20 % (2/10) [6–51] | 60 % (6/10) [31–83] | 50 % (5/10) [24–76] | 100 % (10/10) [72–100] | 100 % (10/10) [72–100] |
| sens | 80 % (8/10) [49–94] | 90 % (9/10) [60–98] | 10 % (1/10) [2–40] | 100 % (10/10) [72–100] | 90 % (9/10) [60–98] |
| origine | 90 % (9/10) [60–98] | 90 % (9/10) [60–98] | 0 % (0/10) [0–28] | 90 % (9/10) [60–98] | 90 % (9/10) [60–98] |
| usage | 60 % (6/10) [31–83] | 60 % (6/10) [31–83] | 40 % (4/10) [17–69] | 100 % (10/10) [72–100] | 80 % (8/10) [49–94] |

## Commentaires

- Q03910 (sens, écrite par le SLM, Partielle) : Usage incomplet (« ingratitude » oubliée) et faute « insulète ».
- Q05341 (générique, écrite par le SLM, Partielle) : Présente l'anecdote des brigands comme la situation d'emploi ; le vrai usage (« faire de l'esprit au mauvais moment ») manque.
- Q07730 (exemple, écrite par le SLM, Partielle) : Présente l'usage « Le meilleur placement » comme une traduction ; exemple vague (« acheter un produit pour le mieux ») qui perd l'idée bétail → terre.
- Q02069 (origine, écrite par le SLM, Non) : Ne donne que la traduction ; l'origine (réponse à une femme moquée pour son nez) est dans la fiche mais absente.
- Q03488 (générique, écrite par le SLM, Non) : Phrase d'usage inventée et vide de sens (« la vanité de donner est la vanité générale »).
- Q03052 (générique, écrite par le SLM, Partielle) : Traduction et usage justes, mais ajoute que le Zaatoutt « est un lâche qui doit être réveillé » : c'est lui qui réveille les autres.
- Q01199 (générique, écrite par le SLM, Non) : Usage d'un autre proverbe (« quand le négligeable devient très précieux », repris des exemples du prompt).
- Q05652 (usage, écrite par le SLM, Non) : Usage inversé : « sans trop de détails » alors que le livre dit « quand il faut enjoliver » ; usage collé dans la traduction.
- Q07957 (générique, écrite par le SLM, Non) : Sens inversé : « quand le rêve devient réalité » alors que le livre dit « rêves et chimères ».
- Q09903 (usage, écrite par le SLM, Non) : Présente l'usage comme une traduction ; explication fausse (« acheter et acheter avant de prendre le risque »).
- Q06430 (origine, écrite par le SLM, Oui) : Recopie fidèle de l'explication mais coupée au milieu d'un mot (limite de longueur) ; « marocs ».
- Q00420 (usage, écrite par le SLM, Oui) : Sens juste, phrase agrammaticale (« quand on agissements illégaux »).
- Q08066 (générique, écrite par le SLM, Partielle) : Idée juste (choisir le moment propice) mais c'est la vigne qui parle au vigneron, pas le vigneron à l'homme.
- Q03370 (exemple, écrite par le SLM, Partielle) : Ne donne aucune situation ni l'usage « Chantage » ; seulement la mention des stéréotypes.
- Q00218 (générique, écrite par le SLM, Partielle) : Reformule l'explication (l'âne aux yeux bandés) au lieu de la traduction « Aussi âgé que naïf » ; incomplet.
- Q04344 (usage, info absente : réponse du code, Oui) : Juste (pas de champ usage), mais l'explication suggérait une situation (faire attendre les clients tatillons).
- Q05886 (générique, écrite par le SLM, Non) : Usage d'un autre proverbe (« quand le négligeable devient très précieux », repris des exemples du prompt).
- Q05108 (usage, écrite par le SLM, Non) : Présente l'usage comme une traduction ; « quand on ne répudie pas ses femmes » déforme le sens (décisions hâtives).
- Q04463 (sens, écrite par le SLM, Non) : Phrase d'usage vide de sens (« quand on se déplace de manière déplacée ») au lieu de « fierté déplacée ».
- Q05980 (usage, écrite par le SLM, Non) : Usage présenté comme traduction, puis usage déformé (« moins pressés, s'adapter à la vie ») attribué au livre.
