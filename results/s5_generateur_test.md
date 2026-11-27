# S5 : générateur, SLM avec prompt (sans fine-tuning)

Jeu : `d3/test.jsonl`. Le SLM reçoit seulement la partie française de la fiche du bon proverbe et le type de demande (détecté par règles dans la question) ; il écrit l'explication en français. Le proverbe en arabe et la source avec la page sont ajoutés par le code. On compare à la partie française de la référence.

- **v1** : toute la fiche, consigne générale, `repetition_penalty` 1,1 ; *1 exemple* = un exemple résolu (sens) sur un autre proverbe.
- **v2** : (1) `repetition_penalty` 1,0 ; (2) seulement les champs utiles à la demande ; (3) si le livre n'a pas l'information demandée, le code répond sans appeler le modèle ; (4) 2 exemples résolus du même type de demande et une longueur maximale par type ; (5) garde-fou : si la réponse du modèle a moins de 50 % de mots de la fiche, contient de l'arabe ou un nombre absent de la fiche, on affiche la réponse composée à partir de la fiche.
- **v2.1** : même texte généré que la v2, garde-fou ciblé sur les erreurs vues à l'évaluation manuelle : l'usage du livre doit être repris (60 % de ses mots), la traduction aussi pour les demandes de sens, ce qui est présenté comme traduction doit venir de la traduction, l'origine doit reprendre l'explication, et rien ne doit être recopié des exemples du prompt.
- Décodage glouton. v1 : `no_repeat_ngram_size` 4 de Hugging Face, qui regarde aussi le prompt et empêche donc de recopier la fiche (mots déformés : « littérement », « La Fontane »). v2 : même règle mais seulement sur le texte écrit par le modèle.

## Ce que le modèle écrit lui-même (avant garde-fou)

| Configuration | ROUGE-L | Fidélité à la fiche | Avec un nombre absent de la fiche | Temps / réponse |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct, v1 prompt seul | 0.222 | 30.2 % | 1.0 % | 1.16 s |
| Qwen2.5-0.5B-Instruct, v1 1 exemple | 0.241 | 30.1 % | 1.0 % | 1.56 s |
| Qwen2.5-0.5B-Instruct, v1 1 exemple + correctif | 0.359 | 55.9 % | 0.9 % | 0.44 s |
| Qwen2.5-0.5B-Instruct, v2 (5 améliorations) | 0.704 | 85.1 % | 0.7 % | 0.23 s |
| Qwen2.5-0.5B-Instruct, v2.1 (+ garde-fou ciblé) | 0.704 | 85.1 % | 0.7 % | 0.21 s |
| Qwen2.5-1.5B-Instruct, v1 prompt seul | 0.156 | 11.0 % | 2.3 % | 0.62 s |
| Qwen2.5-1.5B-Instruct, v1 1 exemple | 0.199 | 19.1 % | 1.0 % | 0.98 s |
| Qwen2.5-1.5B-Instruct, v1 1 exemple + correctif | 0.242 | 24.6 % | 0.3 % | 0.66 s |
| Qwen2.5-1.5B-Instruct, v2 (5 améliorations) | 0.603 | 70.5 % | 0.4 % | 0.49 s |
| Qwen2.5-1.5B-Instruct, v2.1 (+ garde-fou ciblé) | 0.603 | 70.5 % | 0.4 % | 0.49 s |

## Réponse finale affichée à l'utilisateur

| Configuration | Écrite par le SLM | Info absente (réponse du code) | Remplacée par le garde-fou | ROUGE-L | Fidélité | Arabe dans le texte français | Longueur |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct, v1 prompt seul | 100.0 % | 0.0 % | 0.0 % | 0.222 | 30.2 % | 0.0 % | 31 mots |
| Qwen2.5-0.5B-Instruct, v1 1 exemple | 100.0 % | 0.0 % | 0.0 % | 0.241 | 30.1 % | 0.3 % | 33 mots |
| Qwen2.5-0.5B-Instruct, v1 1 exemple + correctif | 100.0 % | 0.0 % | 0.0 % | 0.359 | 55.9 % | 0.7 % | 37 mots |
| Qwen2.5-0.5B-Instruct, v2 (5 améliorations) | 75.0 % | 21.0 % | 4.0 % | 0.744 | 83.1 % | 0.0 % | 35 mots |
| Qwen2.5-0.5B-Instruct, v2.1 (+ garde-fou ciblé) | 51.4 % | 21.0 % | 27.6 % | 0.854 | 85.4 % | 0.0 % | 38 mots |
| Qwen2.5-1.5B-Instruct, v1 prompt seul | 100.0 % | 0.0 % | 0.0 % | 0.156 | 11.0 % | 0.2 % | 80 mots |
| Qwen2.5-1.5B-Instruct, v1 1 exemple | 100.0 % | 0.0 % | 0.0 % | 0.199 | 19.1 % | 0.0 % | 53 mots |
| Qwen2.5-1.5B-Instruct, v1 1 exemple + correctif | 100.0 % | 0.0 % | 0.0 % | 0.242 | 24.6 % | 0.0 % | 54 mots |
| Qwen2.5-1.5B-Instruct, v2 (5 améliorations) | 61.6 % | 21.0 % | 17.4 % | 0.746 | 78.8 % | 0.0 % | 39 mots |
| Qwen2.5-1.5B-Instruct, v2.1 (+ garde-fou ciblé) | 43.6 % | 21.0 % | 35.4 % | 0.831 | 81.8 % | 0.0 % | 40 mots |

La réponse de secours du garde-fou est composée à partir de la fiche (comme la référence) : elle gonfle le ROUGE de la réponse finale. Pour comparer les modèles, il faut regarder le premier tableau.

*Fidélité* : part des mots de contenu (4 lettres ou plus, hors mots outils) présents dans la fiche.

## Détecteur de type de demande (règles)

Précision globale : 98.3 % (566/576).

| Demande | Bien détectée |
|---|---|
| equivalent | 100 % (91/91) |
| example | 100 % (91/91) |
| generic | 91 % (101/111) |
| meaning | 100 % (101/101) |
| origin | 100 % (91/91) |
| usage | 100 % (91/91) |

## Par type de demande : ce que le modèle écrit (ROUGE-L / fidélité)

| Demande | Qwen2.5-0.5B-Instruct, v1 prompt seul | Qwen2.5-0.5B-Instruct, v1 1 exemple | Qwen2.5-0.5B-Instruct, v1 1 exemple + correctif | Qwen2.5-0.5B-Instruct, v2 (5 améliorations) | Qwen2.5-0.5B-Instruct, v2.1 (+ garde-fou ciblé) | Qwen2.5-1.5B-Instruct, v1 prompt seul | Qwen2.5-1.5B-Instruct, v1 1 exemple | Qwen2.5-1.5B-Instruct, v1 1 exemple + correctif | Qwen2.5-1.5B-Instruct, v2 (5 améliorations) | Qwen2.5-1.5B-Instruct, v2.1 (+ garde-fou ciblé) |
|---|---|---|---|---|---|---|---|---|---|---|
| equivalent | 0.248 / 35 % | 0.296 / 37 % | 0.427 / 74 % | 0.922 / 90 % | 0.922 / 90 % | 0.156 / 10 % | 0.274 / 23 % | 0.322 / 31 % | 0.828 / 87 % | 0.828 / 87 % |
| example | 0.213 / 28 % | 0.211 / 28 % | 0.309 / 49 % | 0.779 / 74 % | 0.779 / 74 % | 0.123 / 10 % | 0.147 / 13 % | 0.194 / 14 % | 0.549 / 53 % | 0.549 / 53 % |
| generic | 0.244 / 31 % | 0.228 / 25 % | 0.336 / 46 % | 0.617 / 87 % | 0.617 / 87 % | 0.158 / 10 % | 0.205 / 20 % | 0.206 / 20 % | 0.592 / 74 % | 0.592 / 74 % |
| meaning | 0.264 / 33 % | 0.288 / 38 % | 0.500 / 74 % | 0.649 / 93 % | 0.649 / 93 % | 0.188 / 14 % | 0.262 / 27 % | 0.314 / 36 % | 0.611 / 78 % | 0.611 / 78 % |
| origin | 0.198 / 34 % | 0.205 / 27 % | 0.286 / 46 % | 0.876 / 98 % | 0.876 / 98 % | 0.161 / 14 % | 0.156 / 16 % | 0.191 / 23 % | 0.734 / 87 % | 0.734 / 87 % |
| usage | 0.158 / 20 % | 0.215 / 25 % | 0.285 / 46 % | 0.589 / 72 % | 0.589 / 72 % | 0.143 / 8 % | 0.141 / 14 % | 0.223 / 24 % | 0.440 / 51 % | 0.440 / 51 % |

## Exemples (réponse finale complète)

### equivalent — شنو هو المثل الفرنسي اللي كيقابل ما سدت عليه لا عطارين ولا قيساريه؟

**Référence :** Le livre ne cite pas d'équivalent dans d'autres langues. « ما سدت عليه لا عطارين ولا قيسارية » signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d’une personne, d’un évènement, etc…. (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
En fait, il y a beaucoup plus de quartiers commerciaux et artisans dans la ville de Fès qu'on peut voir dans cette traduction. Cependant, je peux vous donner quelques idées sur comment résumer ces lieux :

1. Les "Attarines" étaient des magasins spécialisés dans l'épice.
2. Les "Nejjarites" étaient des artisans travaillant sur le bois.
3. Les "Seffarites" étaient les artisans spécialisés en métal jauni.

Ces lieux ont été célèbres pour leur proximité avec la mosquées et le sanctuaire, où les événements religieux se déroulaient.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
En français, le proverbien traduit serait : "Ni les Attarines, ni la Kissaria, n'ont jamais fermé pour moi."
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
En français, le proverbe traduit par "Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui" se réfère à des quartiers commerciaux et artisans situés dans la vieille ville de Fès, en Algérie. Ils ont fermé leurs boutiques lors des grandes cérémonies religieuses ou de décès, reflétant leur importance culturelle et économique.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Le livre ne cite pas d'équivalent dans d'autres langues. Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ».
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Le livre ne cite pas d'équivalent dans d'autres langues. Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ».
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe exprime l'idée qu'il est impoli ou inapproprié de célébrer ou de pleurer pendant les grandes occasions comme les mariages, les funérailles ou les cérémonies religieuses. Il suggère que ces moments devraient être partagés par tous ceux présents, plutôt que de se concentrer sur les joies ou les peines personnelles.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Un équivalent du proverbu "Ni les 'Attarines', ni la 'Kissaria' n'ont Fermé pour lui" dans une autre langage pourrait être "Aucun ne s'est retiré devant lui". Cette expression est utilisée lorsque quelqu'un cherche à minimiser ou à déprécir la valeur d'une personne, d'un événement, etc., comme c'était le cas lorsqu'on voulait minimiser ou désavantager la valeur d'un lieu ou d'un évènement historique.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Un équivalent de ce proverbe dans une autre langue pourrait être "Ni X, ni Y ont fermé pour lui". Par exemple, "Ni Paris, ni Londres ont fermé leur port pour lui" si on parlait anglais.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Le livre ne cite pas d'équivalent dans d'autres langues. Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ».
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Le livre ne cite pas d'équivalent dans d'autres langues. Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ».
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

### example — كيفاش نستعمل ما سدت عليه فجملة؟

**Référence :** Le proverbe « ما سدت عليه لا عطارين ولا قيسارية » se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». Par exemple, on peut le dire quand on veut minimiser ou déprécier la valeur d’une personne, d’un évènement, etc…. (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Dans une situation où l’on souhaite minimiser ou réduire la valeur d'une personne, d'un événement, etc., on pourrait dire : "Les attarines, les kissrias, et les seffarines ont fermé leur marché pour lui."
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Un exemple de situation pourrait être lorsque quelqu'un souhaite minimiser ou réduire la valeur d'une personne, d'un événement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Un exemple de situation où l'on pourrait dire ce proverbe est lorsqu'on souhaite minimiser ou déprécié la valeur d'un personnage, d'un événement, etc...
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On peut le citer pour évoquer l'idée suivante : « Quand on veut minimiser ou déprécier la valeur d’une personne, d’un évènement, etc… ».
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On peut le citer pour évoquer l'idée suivante : « Quand on veut minimiser ou déprécier la valeur d’une personne, d’un évènement, etc… ».
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Dans une ancienne médina comme Fès, il existe plusieurs quartiers spécialisés dans différents types de commerce. Par exemple, les "Attarines" sont connues pour leur commerce de spices, tandis que les "Nejjaranes" travaillent principalement avec le bois. Ces quartiers ont des traditions particulières liées aux événements importants, comme lorsqu'ils ferment leurs boutiques pendant les grandes cérémonies religieuses ou funéraires. C'est ainsi qu'un proverbe dit : "Ni les 'Attarines', ni la 'Kissaria' n'ont clos pour lui", utilisant cette situation pour exprimer comment certaines personnes peuvent minimiser ou juger médiocrement les valeurs d'autrui.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Un exemple de situation serait lorsque quelqu'un décide de célébrer une grande occasion comme le mariage d'un ami, mais refuse de faire de même lorsqu'il s'agit d'une perte importante pour sa famille. Par exemple, si un membre de votre famille perd son emploi, vous pouvez dire "Ni les 'Attarines', ni la 'Kissaria' n'ont fermer pour lui" pour exprimer qu'il est difficile de voir ses amis commerciaux et artistes travailler pendant cette période difficile.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Un exemple de situation où l'on pourrait dire ce proverbe serait lorsqu'un grand événement se produit dans une ville comme Fès, comme un mariage important ou une cérémonie religieuse. Dans ces moments, les quartiers commerciaux et artistiques de la ville ferment leurs portes pour exprimer leur joie ou leur tristesse. Par exemple, si un mariage était prévu dans le quartier des Attarines, alors tous les magasins et boutiques de cette zone fermeraient leurs portes pendant quelques heures pour souligner l'importance de cet événement.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On peut le dire pour minimiser ou déprécier la valeur d'une personne, d'un évènement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On peut le dire pour minimiser ou déprécier la valeur d'une personne, d'un évènement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

### generic — نسيت المثل كامل، غير عاقل فيه على عطارين وقيسارية، شنو هو؟

**Référence :** Le proverbe « ما سدت عليه لا عطارين ولا قيسارية » se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d’une personne, d’un évènement, etc…. En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «Attarines», quartier spécialisé initialement dans le commerce des épices. Les «Nejjarines», quartier réservé au travail du bois. (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
En effet au cœur des quartiers commerciaux et artisanaux de Fès, les attarinnes et les nejjarines étaient particulièrement animés par leur proximité avec la mosquées et sanctuaires. Cela contribue à leur succès économique et culturel.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe dit qu'il n'y a pas de «Attarine» ou de «Kissariâ» qui ont fermé pour l'homme, car ces quartiers commerciaux et artisans étaient essentiels à Fès, où se trouvait la mosquées et le sanctuaire.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe signifie qu'il est préférable de minimiser ou de déprécié la valeur d'une personne, d'un événement, etc. C'est parce que dans l'ancienne médina de Fès, on trouve des quartiers commerciaux et artisanaux très animés comme les "Attarines", "Nejjarines" et "Seffarines". Ces quartiers se trouvaient près de la mosquée "Karaouyène" et du sanctuaire de Moulay Idriss.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d'une personne, d'un évènement, etc. En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «AttarINES», quartier spécialisé initialement dans le commerce des épices. Les «NeJARINES», quartiers réservés au travail du bois. Les «SeFFARINES», quels que soient les événements, lesquels sont souvent des moments de déesse ou
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d'une personne, d'un évènement, etc. En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «AttarINES», quartier spécialisé initialement dans le commerce des épices. Les «NeJARINES», quartiers réservés au travail du bois. Les «SeFFARINES», quels que soient les événements, lesquels sont souvent des moments de déesse ou
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe exprime l'idée qu'il est impoli ou illégitime de censurener ou de minimiser la valeur d'un individu ou d'un événement par le biais de restrictions commerciales lorsqu'ils se produisent dans un contexte festif ou triste. Il suggère que ces actions seraient considérées comme insensibles et peu respectueuses.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les 'Attarines', ni la 'Kissaria' n'ont Fermé pour lui" est utilisé lorsque quelqu'un cherche à minimiser ou à déprécir la valeur d'une personne, d'un événement, etc... Dans cette situation, ces deux quartiers de Fès, spécialisés dans différents types de commerce et d'artisanat, ont fermé leurs boutiques pendant les grandes cérémonies religieuses ou funéraires. Cela symbolise leur soutien et leur joie lors de ces moments importants.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe exprime qu'on ne ferme pas ses portes aux gens importants ou aux événements majeurs. Il s'agit d'un stratagème courant dans certaines cultures où les entreprises ou les communautés se tiennent prêtes à accueillir les invités importants ou à célébrer les grandes occasions. Dans ce contexte, les "Attarines", "Kissaria" et autres quartiers commerciaux de Fès prenaient leur temps avant de fermer leurs boutiques lors des grandes réunions officielles ou religieuses.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». Il est utilisé pour minimiser ou déprécier la valeur d'une personne, d'un évènement, etc... En effet, au cœur de l'ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants et artisanaux très animés, tels que les «Attarrines», les «Nejjarines», et les «Seffarines». Ces quartiers fermaient leurs boutiques à l'occasion des grands évènements en signe d'allégresse ou de deuil.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». Il est utilisé pour minimiser ou déprécier la valeur d'une personne, d'un évènement, etc... En effet, au cœur de l'ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants et artisanaux très animés, tels que les «Attarrines», les «Nejjarines», et les «Seffarines». Ces quartiers fermaient leurs boutiques à l'occasion des grands évènements en signe d'allégresse ou de deuil.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

### meaning — شنو كيقصدو بـ «ما سدت عليه لا عطارين ولا قيساريه»

**Référence :** « ما سدت عليه لا عطارين ولا قيسارية » signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d’une personne, d’un évènement, etc…. En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «Attarines», quartier spécialisé initialement dans le commerce des épices. Les «Nejjarines», quartier réservé au travail du bois. (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe dit qu'il n'y a pas de «Attarine» ou de «Kissariâ» qui ont fermé pour l'homme, car ces lieux étaient souvent remplis de activités commerciales et artisanales.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe dit qu'il n'y a pas de «Attarine» ou de «Kissariâ» qui ont fermé pour l'homme. C'est parce qu'ils se trouvaient dans des quartiers spécifiques où ils travaillaient.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe signifie : "Ni les Attarines, ni la Kissaria, n'ont fermé pour lui." Il s'agit d'un terme utilisé pour désigner une situation où quelque chose a été interrompu ou réduit à néant.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d'une personne, d'un évènement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d'une personne, d'un évènement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les 'Attarines', ni la 'Kissaria' n'ont Fermé pour lui" exprime une situation où quelqu'un est traité de manière méprisable ou sous-estimée par ses semblables. Dans cette histoire, il s'agit d'une façon de minimiser ou de dévaloriser la valeur d'une personne, d'un événement, etc., en utilisant comme exemple deux quartiers spécifiques de la ville de Fès, Maroc. Ces quartiers étaient spécialisés dans différents types de commerce et travaux, mais lors des grandes occasions comme les festivals ou les funérailles, ils se rendaient invisibles, fermant leurs boutiques pour célébrer ou pleurer ensemble. Cela montre comment certaines personnes peuvent être considérées comme secondaires ou moins importantes dans leur communauté, même si elles jouent un rôle important dans la vie quotidienne.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les 'Attarines', ni la 'Kissaria' n'ont Fermé pour lui" signifie qu'on minimise ou déprécie la valeur d'une personne, d'un événement, etc... Au cœur de Fès, ville ancienne, se trouvent des quartiers spécialisés comme les "Attarines", "Nejjarinas" et "Seffarinas". Ces quartiers ferment leurs boutiques lors des grandes occasions, comme les festivals ou les funérailles, exprimant ainsi leur joie ou tristesse.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie qu'on ne peut pas faire une chose comme celle-là. Il est utilisé lorsque quelqu'un essaie de minimiser ou de déprécier la valeur d'une personne, d'un événement, etc... Par exemple, si vous voulez dire que quelqu'un est trop cher, vous pouvez dire "Ni les Attarines, ni la Kissaria n'ont fermé pour lui".
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». Il est utilisé pour minimiser ou déprécier la valeur d'une personne, d'un événement, etc. En effet, au cœur de l'ancienne médina de Fès (Fès El Bali), on trouve des quartiers commerçants et artisanaux très animés, tels que les «Attarrines», le «Nejjarines», et les «Seffarines». Ces quartiers fermaient leurs boutiques à l'occasion des grands événements, comme les degrés de deuil ou d'all
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». Il est utilisé pour minimiser ou déprécier la valeur d'une personne, d'un événement, etc. En effet, au cœur de l'ancienne médina de Fès (Fès El Bali), on trouve des quartiers commerçants et artisanaux très animés, tels que les «Attarrines», le «Nejjarines», et les «Seffarines». Ces quartiers fermaient leurs boutiques à l'occasion des grands événements, comme les degrés de deuil ou d'all
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

### origin — واش عمركم تساءلتو منين جا المثل المغربي: ما سدت عليه

**Référence :** Le livre l'explique ainsi : En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «Attarines», quartier spécialisé initialement dans le commerce des épices. Les «Nejjarines», quartier réservé au travail du bois. Les «Seffarines», quartier réservé au travail du métal jaune (le cuivre) etc… Le tout gravite autour de la mosquée «Karaouyène» (première université du monde musulman) et du sanctuaire de Moulay Idriss (fondateur de Fès). Ces quartiers fermaient leurs boutiques à l’occasion des grands évènements en signe d'allégresse ou de deuil : d’où le proverbe cité ci-dessus. (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les Attarines, ni la Kissaria n'ont jamais fermé pour eux" a ses origines dans l'ancienne Médina de Fes, une ville musulmane au Moyen-Orient. Lorsque les événements importants se produisent, comme lors de l'élection de Mouloud Saïd, le proverbedit mentionné est utilisé pour minimiser ou décriminer la valeur d'un individu, d'un événement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les 'Attarines', ni la 'Kissaria' n'ont clos pour lui" est une référence à la vie de M. Abdallah el Attarin, un homme politique et intellectuel marocain célèbre. Il a été élu président de la République centrale marocaine en 1976, mais son mandat s'est terminé rapidement après avoir été victime d'un attentat凶杀事件。M. Abdallah est connu pour ses discours politiques et ses interventions dans les affaires publiques. Il a également joué un rôle important dans la révolution marocaine de 1956.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les 'Attarines', ni la 'Kissaria' n'ont fermé pour lui" est une référence à la situation où les quartiers commerciaux et artisanaux de Fès, situés sur les rives du Bou-Regreg, ont fermé leurs portes lors des grandes élections nationales en 1956. Cela a conduit à une réduction significative de la population, ce qui a entraîné une diminution de la valeur d'entreprises et d'activités locales.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Le livre explique : En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «Attarines», quartier spécialisé initialement dans le commerce des épices. Les «Nejjarines», quartIER réservé au travail du bois. Les «Seffarines», qu'il fallait travailler du métal jaune (le cuivre) etc... Le tout gravite autour de la mosquée «Karaouyène» (première université du monde musulman) et du sanctuaire de Moulay Idriss (fondateur de Fès). Ces quartiers fermaient leurs boutiques à l’
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Le livre explique : En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «Attarines», quartier spécialisé initialement dans le commerce des épices. Les «Nejjarines», quartIER réservé au travail du bois. Les «Seffarines», qu'il fallait travailler du métal jaune (le cuivre) etc... Le tout gravite autour de la mosquée «Karaouyène» (première université du monde musulman) et du sanctuaire de Moulay Idriss (fondateur de Fès). Ces quartiers fermaient leurs boutiques à l’
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les 'Attarines', ni la 'Kissaria' n'ont Fermé pour lui" est une expression utilisée pour décrire une situation où quelqu'un est considéré comme secondaire ou inférieur par rapport à d'autres personnes ou événements. Cette citation provient d'une description des quartiers commerciaux et artistiques anciens de Fès, Maroc. Dans ces quartiers, les boutiques se ferment lors des grandes occasions, comme les festivals ou les funérailles, symbolisant ainsi l'importance de ces lieux dans la vie quotidienne de la ville.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Cette expression provient de l'histoire de Fès, une ville ancienne située au cœur de la Méditerranée. Dans cette ville, plusieurs quartiers commerciaux et artistiques ont existé, chacun spécialisés dans différents types de produits. Par exemple, les "Attarines" étaient connus pour leur commerce de piments, tandis que les "Kissaria" vendaient des vêtements. Ces quartiers avaient des boutiques fermées pendant les grandes cérémonies religieuses ou funèbres, comme celles liées à la mosquéd' Karaouyène et au sanctuaire du fondateur de la ville, Moulay Iddriss. C'est ainsi qu'on peut dire que ces quartiers "fermaient" leurs boutiques lors des événements importants, ce qui a donné naissance à ce proverbe.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Cette expression provient de l'histoire de Fès, une ville ancienne située au cœur de l'Afrique du Nord. Elle est liée aux traditions commerciales et religieuses de cette région. 

Au cœur de l'ancienne médina de Fès se trouvent plusieurs quartiers spécialisés dans diverses industries. Par exemple, les "Attarines" étaient principalement connus pour leur commerce en épices, tandis que les "Nejjarines" travaillaient le bois. Les "Seffarines", quant à eux, s'occupaient du travail du métal jaune.

Ces quartiers avaient une habitude particulière lors des grandes occasions comme les festivals ou les funérailles. Ils faisaient claquer leurs portes pour exprimer leur joie ou leur tristesse. C'est ainsi qu'on a développé ce proverbe, qui signifie que ces quartiers fermèrent leurs bout
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Le livre explique que dans l'ancienne médina de Fès, il y avait des quartiers commerçants et artisanaux tels que les «Attarines», les «Nejjarines», et les «Seffarines». Ces quartiers étaient spécialisés dans différents types de commerce et travaux. Le tout gravitait autour de la mosquée «Karaouyène» et du sanctuaire de Moulay Idriss. Ces quartiers fermait leurs boutiques à l'occasion des grands événements en signe d'allégresse ou de deuil. D'où le proverbe cité.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Le livre explique que dans l'ancienne médina de Fès, il y avait des quartiers commerçants et artisanaux tels que les «Attarines», les «Nejjarines», et les «Seffarines». Ces quartiers étaient spécialisés dans différents types de commerce et travaux. Le tout gravitait autour de la mosquée «Karaouyène» et du sanctuaire de Moulay Idriss. Ces quartiers fermait leurs boutiques à l'occasion des grands événements en signe d'allégresse ou de deuil. D'où le proverbe cité.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

### usage — فاش كيستعملو الناس ما سدت عليه لا عطارين وا قيساريه؟

**Référence :** Le proverbe « ما سدت عليه لا عطارين ولا قيسارية » se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d’une personne, d’un évènement, etc…. (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Dans une situation où on souhaite minimiser ou réduire la valeur d'une personne, d'un événement, etc., on peut utiliser ce proverbialement.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Dans une situation où on souhaite minimiser ou réduire la valeur d'une personne, d'un événement, etc., on peut utiliser ce proverbialement.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
Dans une situation où on souhaite minimiser ou déprécié la valeur d'une personne, d'un événement, etc., on peut utiliser ce proverbe.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». Il est utilisé pour minimiser ou déprécier la valeur d'une personne, d'un évènement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». Il est utilisé pour minimiser ou déprécier la valeur d'une personne, d'un évènement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe est utilisé lorsqu'on souhaite minimiser ou désavantager une personne, un événement ou quelque chose d'autre. Il s'agit d'un avertissement contre la manière dont certaines personnes peuvent décider de fermer leurs activités commerciales pendant des célébrations importantes ou durant des périodes difficiles. Cela montre comment ces quartiers commerciaux, comme ceux mentionnés dans la fiche (Les Attarines, Les Nekjarines, Les Seffarines), ont été conçus pour être fermés aux affaires pendant les grandes occasions, illustrant ainsi leur fonctionnalité sociale et culturelle.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
On emploie cette expression lorsque quelqu'un ou quelque chose est considéré comme inférieur ou moins important qu'un autre. Par exemple, si vous voulez minimiser ou désavouer une personne ou un événement, vous pouvez dire "Ni les 'Attarines', ni la 'Kissaria' n'ont Fermé pour lui".
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v1 1 exemple + correctif :** « ما سدت عليه لا عطارين ولا قيسارية »
On emploie ce proverbe lorsqu'on veut minimiser ou déprécier la valeur d'une personne, d'un événement, etc... Par exemple, si quelqu'un dit qu'un certain personnage est "ni les 'Attarines', ni la 'Kissaria' n'ont fermé pour lui", cela signifie qu'il a été rejeté ou ignoré pendant ces périodes importantes.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2 (5 améliorations) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». Il est utilisé lorsqu'on veut minimiser ou déprécier la valeur d'une personne, d'un événement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-1.5B-Instruct, v2.1 (+ garde-fou ciblé) :** « ما سدت عليه لا عطارين ولا قيسارية »
Ce proverbe signifie : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». Il est utilisé lorsqu'on veut minimiser ou déprécier la valeur d'une personne, d'un événement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)
