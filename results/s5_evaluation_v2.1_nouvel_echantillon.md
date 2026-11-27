# S5 : évaluation manuelle du générateur (Qwen2.5-0.5B, v2.1, nouvel échantillon)

**Annotateur :** Claude (Opus 5.5), 26/11/2026, en suivant ces consignes, sur un échantillon qui n'a pas servi à régler le garde-fou de la v2.1. À relire par un humain (idéalement un locuteur natif) avant de citer les chiffres.

60 réponses annotées à la main (tirées au hasard dans le test, 10 par type de demande ; annotation à l'aveugle : l'origine de la réponse n'était pas visible). Entre crochets : intervalle de confiance à 95 % (Wilson).

## Résultat global

| Correcte (stricte) | Correcte ou partielle | Invente | Répond à la demande | Français correct |
|---|---|---|---|---|
| 90 % (54/60) [80–95] | 97 % (58/60) [89–99] | 7 % (4/60) [3–16] | 98 % (59/60) [91–100] | 95 % (57/60) [86–98] |

## Par origine de la réponse

| Groupe | Correcte (stricte) | Correcte ou partielle | Invente | Répond à la demande | Français correct |
|---|---|---|---|---|---|
| remplacée par le garde-fou | 100 % (17/17) [82–100] | 100 % (17/17) [82–100] | 0 % (0/17) [0–18] | 100 % (17/17) [82–100] | 100 % (17/17) [82–100] |
| info absente : réponse du code | 100 % (12/12) [76–100] | 100 % (12/12) [76–100] | 0 % (0/12) [0–24] | 100 % (12/12) [76–100] | 100 % (12/12) [76–100] |
| écrite par le SLM | 81 % (25/31) [64–91] | 94 % (29/31) [79–98] | 13 % (4/31) [5–29] | 97 % (30/31) [84–99] | 90 % (28/31) [75–97] |

## Par type de demande

| Groupe | Correcte (stricte) | Correcte ou partielle | Invente | Répond à la demande | Français correct |
|---|---|---|---|---|---|
| équivalent | 90 % (9/10) [60–98] | 90 % (9/10) [60–98] | 0 % (0/10) [0–28] | 90 % (9/10) [60–98] | 100 % (10/10) [72–100] |
| exemple | 90 % (9/10) [60–98] | 100 % (10/10) [72–100] | 10 % (1/10) [2–40] | 100 % (10/10) [72–100] | 100 % (10/10) [72–100] |
| générique | 80 % (8/10) [49–94] | 100 % (10/10) [72–100] | 10 % (1/10) [2–40] | 100 % (10/10) [72–100] | 90 % (9/10) [60–98] |
| sens | 90 % (9/10) [60–98] | 90 % (9/10) [60–98] | 10 % (1/10) [2–40] | 100 % (10/10) [72–100] | 90 % (9/10) [60–98] |
| origine | 100 % (10/10) [72–100] | 100 % (10/10) [72–100] | 0 % (0/10) [0–28] | 100 % (10/10) [72–100] | 90 % (9/10) [60–98] |
| usage | 90 % (9/10) [60–98] | 100 % (10/10) [72–100] | 10 % (1/10) [2–40] | 100 % (10/10) [72–100] | 100 % (10/10) [72–100] |

## Commentaires

- Q01405 (équivalent, écrite par le SLM, Non) : Ne donne que la traduction alors que la fiche cite deux équivalents (grec, indien).
- Q05123 (générique, écrite par le SLM, Partielle) : « décisions hâtives ou inconscientes » au lieu de « inconsidérées » ; « on fait des décisions ».
- Q03145 (usage, écrite par le SLM, Partielle) : Présente l'usage comme le sens, traduction absente ; ajoute « dans un milieu de désaccord ».
- Q00979 (origine, écrite par le SLM, Oui) : Recopie fidèle de l'explication, mais « fer à chevelure » au lieu de « fer à cheval ».
- Q07521 (générique, écrite par le SLM, Partielle) : Idée des injures qui restent, mais invente « les nouvelles idées ou innovations » (déformation de l'équivalent italien).
- Q03592 (sens, écrite par le SLM, Non) : Phrase d'usage vide de sens (« les débuts révélateurs sont des personnes qui sont maries »).
- Q06531 (exemple, écrite par le SLM, Partielle) : Usage juste (obstination) puis ajout inventé « ou l'on se déplace dans un autre lieu ».
