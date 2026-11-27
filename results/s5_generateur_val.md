# S5 : générateur, SLM avec prompt (sans fine-tuning)

Jeu : `d3/val.jsonl`. Le SLM reçoit seulement la partie française de la fiche du bon proverbe et le type de demande (détecté par règles dans la question) ; il écrit l'explication en français. Le proverbe en arabe et la source avec la page sont ajoutés par le code. On compare la partie écrite par le modèle à la partie française de la référence. *1 exemple* = un exemple résolu sur un autre proverbe avant la demande. Décodage glouton, `repetition_penalty` 1,1, `no_repeat_ngram_size` 4.

| Modèle | Réponses | ROUGE-L | Fidélité à la fiche | Réponses avec un nombre absent de la fiche | Réponses contenant de l'arabe | Réponse en français | Longueur (mots) | Temps par réponse |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct, prompt seul | 16 | 0.169 | 25.3 % | 0.0 % | 0.0 % | 100.0 % | 36 | 0.34 s |
| Qwen2.5-0.5B-Instruct, 1 exemple | 16 | 0.228 | 17.4 % | 12.5 % | 0.0 % | 100.0 % | 42 | 0.47 s |

*Fidélité* : part des mots de contenu de la réponse (4 lettres ou plus, hors mots outils) qui apparaissent dans la fiche ; une valeur basse signale des ajouts non tirés du livre.

## Détecteur de type de demande (règles)

Précision globale : 100.0 % (364/364).

| Demande | Bien détectée |
|---|---|
| generic | 100 % (91/91) |
| meaning | 100 % (91/91) |
| origin | 100 % (91/91) |
| word | 100 % (91/91) |

## Par type de demande (ROUGE-L / fidélité)

| Demande | Qwen2.5-0.5B-Instruct, prompt seul | Qwen2.5-0.5B-Instruct, 1 exemple |
|---|---|---|
| generic | 0.201 / 30 % | 0.224 / 20 % |
| meaning | 0.156 / 21 % | 0.319 / 24 % |
| origin | 0.135 / 25 % | 0.175 / 13 % |
| word | 0.186 / 25 % | 0.196 / 13 % |

## Exemples (réponse finale complète)

### generic — واش كتعرف شي مثل فيه عطارين وقيسارية؟

**Référence :** « ما سدت عليه لا عطارين ولا قيسارية » signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d’une personne, d’un évènement, etc…. En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «Attarines», quartier spécialisé initialement dans le commerce des épices. Les «Nejjarines», quartier réservé au travail du bois. (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
En effet au cœur des quartiers commerciaux et artisanaux de Fès, les attarinnes et les nejjarines étaient particulièrement animés par leur proximité avec la mosquées et sanctuaires. Cela contribue à leur succès économique et culturel.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe dit qu'il n'y a pas de «Attarine» ou de «Kissariâ» qui ont fermé pour l'homme, car ces quartiers commerciaux et artisans étaient essentiels à Fès, où se trouvait la mosquées et le sanctuaire.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

### meaning — شنو كيقول المثل ما سدت عليه لا عطارين ولا قسارية

**Référence :** « ما سدت عليه لا عطارين ولا قيسارية » signifie littéralement : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». On l'emploie quand on veut minimiser ou déprécier la valeur d’une personne, d’un évènement, etc…. En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «Attarines», quartier spécialisé initialement dans le commerce des épices. Les «Nejjarines», quartier réservé au travail du bois. (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe dit qu'il n'y a pas de «Attarine» ou de «Kissariâ» qui ont fermé pour l'homme, car ces lieux étaient souvent remplis de activités commerciales et artisanales.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe dit qu'il n'y a pas de «Attarine» ou de «Kissariâ» qui ont fermé pour l'homme. C'est parce qu'ils se trouvaient dans des quartiers spécifiques où ils travaillaient.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

### origin — شنو هي القصة ديال ما سدت عليه لا عطارين قيسارية؟

**Référence :** D'après le livre : En effet au cœur de l’ancienne médina de Fès (Fès El Bali), on découvre des quartiers commerçants, et artisanaux très animés, tels que: Les «Attarines», quartier spécialisé initialement dans le commerce des épices. Les «Nejjarines», quartier réservé au travail du bois. Les «Seffarines», quartier réservé au travail du métal jaune (le cuivre) etc… Le tout gravite autour de la mosquée «Karaouyène» (première université du monde musulman) et du sanctuaire de Moulay Idriss (fondateur de Fès). Ces quartiers fermaient leurs boutiques à l’occasion des grands évènements en signe d'allégresse ou de deuil : d’où le proverbe cité ci-dessus. (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les Attarines, ni la Kissaria n'ont jamais fermé pour eux" a ses origines dans l'ancienne Médina de Fes, une ville musulmane au Moyen-Orient. Lorsque les événements importants se produisent, comme lors de l'élection de Mouloud Saïd, le proverbedit mentionné est utilisé pour minimiser ou décriminer la valeur d'un individu, d'un événement, etc.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les 'Attarines', ni la 'Kissaria' n'ont clos pour lui" est une référence à la vie de M. Abdallah el Attarin, un homme politique et intellectuel marocain célèbre. Il a été élu président de la République centrale marocaine en 1976, mais son mandat s'est terminé rapidement après avoir été victime d'un attentat凶杀事件。M. Abdallah est connu pour ses discours politiques et ses interventions dans les affaires publiques. Il a également joué un rôle important dans la révolution marocaine de 1956.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

### word — شنو كتعني قيسارية فهاد المثل: ما سدت عليه لا عطارين ولا قيسارية؟

**Référence :** Le livre ne donne pas de définition de ce mot. Le proverbe « ما سدت عليه لا عطارين ولا قيسارية » se traduit par : « Ni les «Attarines», ni la «Kissaria» n'ont fermé pour lui ». (Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, prompt seul :** « ما سدت عليه لا عطارين ولا قيسارية »
Le proverbe "Ni les Attarines, ni la Kissaria n'ont ferme pour lui" exprime une attitude critique sur les activités commerciales et artistiques dans les quartiers communs de Fès. Il suggère qu'il est préférable de minimiser ou de déprécié les valeurs associées aux activités économiques et culturelles, comme celles des quartiers attirants.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)

**Qwen2.5-0.5B-Instruct, 1 exemple :** « ما سدت عليه لا عطارين ولا قيسارية »
Le mot "attarins" signifie "qui se réfugient dans les boudoirs". Il est utilisé pour désigner les quartiers commerciaux et artisans situés dans la vieille ville de Fès.
(Source : « Un bouquet de proverbes marocains » (M. Kabbaj et M. Cherradi Fadili), p. 3.)
