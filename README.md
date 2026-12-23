# Compte Rendu de TP : Transformers avec Hugging Face (BERT & GPT)

* **Université :** Université de Nouakchott Al Aasriya — Master Intelligence Artificielle (NLPCV)
* **Module :** Module 1 — TP0
* **Étudiante :** Khadijetou Nouredine Sow C17879

---

## Partie 1 — Prise en main

**1. Quel est le résultat d’une analyse de sentiment sur une phrase positive ?**  
Lorsqu’on passe une phrase positive dans un pipeline d’analyse de sentiment sous Hugging Face, le modèle renvoie un dictionnaire contenant deux informations principales : l’étiquette prédite (généralement `'POSITIVE'`, ou parfois une note en étoiles selon le modèle choisi) et un score de confiance compris entre `0` et `1` (par exemple `0.998`), qui reflète la probabilité estimée que la phrase appartienne bien à cette classe.

**2. Quel type de modèle est utilisé dans cette tâche ?**  
Pour l’analyse de sentiment, on utilise un modèle de type **Encodeur seul (Encoder-only)**, comme BERT ou DistilBERT, auquel on ajoute une couche linéaire de classification au-dessus de la représentation globale de la séquence. Ce choix s’explique par le fait que la classification de texte nécessite avant tout de comprendre le sens global de la phrase plutôt que de générer de nouveaux mots.

**3. Quelle est la différence entre un modèle Encoder et Decoder ?**  
* **Modèle Encoder :** Il lit l’intégralité de la séquence d’entrée en même temps grâce à une attention bidirectionnelle : chaque mot peut ainsi s’appuyer sur ceux qui le précèdent et ceux qui le suivent pour construire une représentation contextuelle riche (idéal pour la classification, la reconnaissance d’entités ou l’extraction d’informations).
* **Modèle Decoder :** Il fonctionne de manière autorégressive et unidirectionnelle (de gauche à droite) : grâce à un masque causal, chaque token ne voit que les tokens précédents, ce qui lui permet de prédire le mot suivant pas à pas et donc de générer du texte de façon cohérente.

**4. Le modèle comprend-il toute la phrase ou seulement une partie ? Justifier.**  
Le modèle prend en compte **toute la phrase simultanément** (dans la limite de sa taille maximale de contexte, généralement 512 tokens pour BERT). Grâce au mécanisme de *self-attention* bidirectionnelle, chaque token interagit avec l’ensemble des autres tokens de la phrase. Cela lui permet de saisir des nuances importantes comme la négation (« pas mal du tout ») ou l’ironie, ce qui serait impossible s’il se contentait d’analyser quelques mots isolés.

---

## Partie 2 — Tokenization

**1. Que représentent les `input_ids` ?**  
Les `input_ids` sont une liste d’entiers correspondant aux identifiants numériques uniques de chaque token dans le vocabulaire du modèle (par exemple le vocabulaire WordPiece de BERT). Chaque mot ou sous-mot de la phrase est remplacé par son index afin de pouvoir être traité mathématiquement.

**2. Quel est le rôle du `attention_mask` ?**  
Le `attention_mask` est un vecteur binaire (composé de `0` et de `1`) de même longueur que les `input_ids`. Il indique au modèle quels tokens contiennent une réelle information (valeur `1`) et quels tokens correspondent uniquement à du remplissage ou *padding* (valeur `0`), afin que ces derniers soient ignorés lors du calcul des scores d’attention.

**3. Quels sont les tokens spéciaux utilisés dans BERT ?**  
BERT s’appuie principalement sur cinq tokens spéciaux :
* `[CLS]` : début de séquence
* `[SEP]` : séparateur ou fin de séquence
* `[PAD]` : remplissage pour égaliser la longueur des phrases d’un batch
* `[UNK]` : pour représenter les mots inconnus absents du vocabulaire
* `[MASK]` : utilisé durant le pré-entraînement pour masquer certains mots à deviner

**4. Quel est le rôle du token `[CLS]` ?**  
Placé systématiquement au tout début de chaque séquence d’entrée, le token `[CLS]` (*Classification*) sert à agréger la représentation sémantique globale de toute la phrase. À la sortie du modèle, le vecteur caché associé à ce token est directement transmis à la tête de classification pour prédire la classe du texte.

**5. Quel est le rôle du token `[SEP]` ?**  
Le token `[SEP]` (*Separator*) marque la fin d’une phrase ou permet de délimiter deux segments distincts au sein d’une même entrée, par exemple entre une question et un passage de contexte en *Question Answering*, ou entre deux phrases lors d’une tâche d’inférence.

**6. Pourquoi transforme-t-on le texte en tokens numériques ?**  
Un réseau de neurones est une architecture purement mathématique qui effectue des opérations matricielles et ne peut pas manipuler directement des chaînes de caractères. La conversion en identifiants numériques permet d’aller chercher dans une matrice d’embeddings les vecteurs continus associés à chaque token, sur lesquels le modèle pourra ensuite calculer des représentations contextuelles.

**7. Quel lien existe entre les tokens et les vecteurs Q, K, V ?**  
Une fois chaque token converti en vecteur d’embedding (auquel on ajoute l’encodage positionnel), le modèle projette ce vecteur à travers trois matrices de poids apprises durant l’entraînement pour obtenir trois nouveaux vecteurs :
* **Query (`Q`) :** ce que le token cherche chez les autres
* **Key (`K`) :** ce que le token propose comme information pour être trouvé
* **Value (`V`) :** le contenu réel transmis une fois l’attention calculée

---

## Partie 3 — Fine-tuning BERT

**1. Qu’est-ce que le fine-tuning ?**  
Le *fine-tuning* (ou ajustement fin) consiste à partir d’un modèle déjà pré-entraîné sur un très grand volume de textes génériques, à lui ajouter une couche de sortie adaptée à notre problème précis, puis à poursuivre son entraînement sur un jeu de données étiqueté plus restreint afin d’ajuster ses poids à la tâche cible.

**2. Quelle est la différence entre un modèle pré-entraîné et un modèle fine-tuné ?**  
* **Modèle pré-entraîné :** Il possède une connaissance générale de la langue (syntaxe, grammaire, relations sémantiques) acquise de manière auto-supervisée (via le *Masked Language Modeling* pour BERT), mais sa tête de classification n’est pas encore spécialisée.
* **Modèle fine-tuné :** Il a été réentraîné sur une tâche spécifique (comme la détection de spams ou l’analyse de sentiment) : ses représentations internes et sa couche de sortie sont optimisées pour produire des prédictions fiables sur ce domaine précis.

**3. Pourquoi utilise-t-on un dataset comme IMDB ?**  
Le dataset IMDB est une référence standard en traitement automatique du langage naturel pour l’analyse de sentiment. Il regroupe 50 000 critiques de films équilibrées (25 000 positives et 25 000 négatives), suffisamment longues et nuancées pour évaluer la capacité d’un modèle à comprendre des opinions complexes plutôt que de simples mots-clés.

**4. Quel est le rôle du preprocessing (tokenization) avant l’entraînement ?**  
Le *preprocessing* transforme les textes bruts du dataset en tenseurs numériques directement exploitables par PyTorch ou TensorFlow. Il découpe les phrases en sous-mots compatibles avec le vocabulaire de BERT, ajoute les tokens spéciaux `[CLS]` et `[SEP]`, et génère les `input_ids` ainsi que les `attention_mask` nécessaires au calcul par lots (*batches*).

**5. Pourquoi utilise-t-on le padding et la troncature ?**  
Les modèles traitent les données par lots sous forme de matrices rectangulaires, ce qui impose que toutes les séquences d’un même batch aient exactement la même longueur. Le *padding* complète les phrases trop courtes avec des tokens `[PAD]`, tandis que la troncature coupe les phrases trop longues afin de ne pas dépasser la limite architecturale du modèle (512 tokens) ni saturer la mémoire GPU.

**6. Quel type de tâche est traité ici ?**  
Il s’agit d’une tâche de **classification binaire de séquences** (*Sequence Classification*), où l’objectif est d’attribuer une étiquette unique (positif ou négatif) à chaque critique de film prise dans son ensemble.

**7. Quelle performance peut-on attendre et pourquoi ?**  
Sur un jeu de données comme IMDB, un modèle tel que `bert-base-uncased` atteint généralement une précision (*accuracy*) comprise entre **92 % et 94 %** dès quelques époques d’entraînement. Cette performance élevée s’explique par la richesse des représentations linguistiques déjà acquises lors du pré-entraînement sur des milliards de mots, ce qui évite au modèle de devoir réapprendre la langue à partir de zéro.

---

## Partie 4 — Analyse de l’attention

**1. Qu’est-ce qu’une matrice d’attention ?**  
Une matrice d’attention est un tableau numérique qui contient les poids d’attention normalisés (via une fonction *Softmax*) entre chaque paire de tokens d’une séquence. Elle traduit concrètement à quel point chaque mot s’appuie sur les autres mots de la phrase pour construire sa propre représentation.

**2. Quelles sont les dimensions d’une matrice d’attention ?**  
Pour une couche donnée et une seule séquence, le tenseur d’attention est généralement de dimension `(batch_size, num_heads, seq_len, seq_len)`. Si l’on observe une seule tête d’attention pour une phrase de longueur N, la matrice est tout simplement carrée de taille N × N.

**3. Que représente chaque dimension ?**  
* `batch_size` : nombre de phrases traitées simultanément
* `num_heads` : nombre de têtes d’attention parallèles dans la couche (par exemple 12 sur BERT-base)
* `seq_len` (1re dimension) : tokens émetteurs de la requête (*Queries*)
* `seq_len` (2e dimension) : tokens cibles observés (*Keys*)

**4. Comment interpréter les scores d’attention ?**  
Chaque score est compris entre `0` et `1`, et la somme des scores sur une même ligne vaut `1`. Plus le score entre un mot A (ligne) et un mot B (colonne) est proche de `1`, plus le modèle accorde d’importance au mot B pour interpréter le sens du mot A dans ce contexte.


**5. Pourquoi certains mots ont plus d’importance que d’autres ?**  
Dans une phrase, tous les mots n’apportent pas la même charge sémantique. Les mots porteurs de sens (verbes d’action, adjectifs qualificatifs, noms clés ou adverbes de négation) reçoivent davantage d’attention car ils lèvent l’ambiguïté syntaxique ou sémantique, contrairement aux mots-outils fréquents (articles, prépositions) qui jouent surtout un rôle grammatical.

**6. Donner un exemple de relation entre deux mots dans une phrase.**  
Dans la phrase *« Le chat dort sur le tapis parce qu’il est fatigué »*, la tête d’attention associée au pronom **« il »** va attribuer un score très élevé au nom **« chat »** plutôt qu’à « tapis ». Le modèle résout ainsi la coréférence en reliant le pronom à son antécédent logique.

**7. Pourquoi le mécanisme d’attention est-il essentiel dans les Transformers ?**  
Contrairement aux réseaux récurrents (RNN ou LSTM) qui lisent le texte séquentiellement et peinent à retenir les dépendances lointaines, l’attention établit un lien direct en une seule étape entre n’importe quels mots de la phrase, quelle que soit la distance qui les sépare. De plus, elle permet de paralléliser massivement les calculs sur GPU.

---

## Partie 5 — Comparaison BERT vs GPT

**1. Quelle est la différence fondamentale entre BERT et GPT ?**  
La différence fondamentale réside dans leur architecture et leur objectif de pré-entraînement : **BERT** repose uniquement sur la partie Encodeur du Transformer (pré-entraîné à deviner des mots masqués grâce à tout le contexte), tandis que **GPT** repose uniquement sur la partie Décodeur (pré-entraîné à prédire le mot suivant dans une séquence).

**2. Que signifie bidirectionnel vs unidirectionnel ?**  
* **Bidirectionnel (BERT) :** le modèle observe simultanément le contexte situé à gauche et à droite d’un mot pour en déduire le sens.
* **Unidirectionnel ou causal (GPT) :** le modèle ne lit la phrase que de gauche à droite : pour traiter un mot, il n’a accès qu’aux mots qui le précèdent et ignore totalement la suite.

**3. Pourquoi GPT est capable de générer du texte ?**  
GPT est entraîné dès l’origine sur une tâche de modélisation causale du langage : étant donné une suite de mots, il calcule la distribution de probabilité du mot suivant. En réinjectant chaque mot généré à la fin de l’entrée (approche autorégressive), il peut poursuivre un texte de façon fluide et cohérente sur de longs paragraphes.

**4. Pourquoi BERT ne génère-t-il pas du texte naturellement ?**  
BERT a été conçu pour produire une représentation globale d’une phrase complète déjà connue, et non pour prédire la suite d’un texte mot après mot. Comme chaque token voit à la fois le passé et le futur durant son entraînement, il ne possède pas de masque causal empêchant la fuite d’information, ce qui le rend inadapté à la génération séquentielle naturelle.

**5. Donner des cas d’usage pour BERT.**  
BERT excelle dans toutes les tâches de compréhension et d’analyse de texte :
* Analyse de sentiment
* Classification thématique d’articles ou d’emails
* Détection de spams
* Reconnaissance d’entités nommées (NER)
* Extraction de réponses dans un document (*Question Answering*)
* Recherche sémantique via des embeddings

**6. Donner des cas d’usage pour GPT.**  
GPT est particulièrement adapté aux tâches génératives et conversationnelles :
* Rédaction d’articles ou d’emails
* Chatbots et assistants virtuels
* Résumé automatique abstrait
* Traduction
* Génération et complétion de code informatique
* Reformulation de textes

---

## Partie 6 — Question Answering

**1. Qu’est-ce que le Question Answering ?**  
Le *Question Answering* (QA) est une tâche de traitement du langage naturel dans laquelle le modèle reçoit une question formulée en langage naturel ainsi qu’un texte de référence (le contexte), et doit fournir une réponse précise directement appuyée sur les informations contenues dans ce passage.

**2. Quelle est la nature de la réponse retournée par le modèle ?**  
Dans le cadre du *Question Answering* extractif (comme avec BERT sur le dataset SQuAD), la réponse retournée n’est pas rédigée par le modèle : il s’agit d’un **segment exact** (un sous-ensemble de mots contigus) directement extrait tel quel du texte de contexte.

**3. Que représente le score associé à la réponse ?**  
Le score retourné avec la réponse correspond au degré de confiance du modèle quant à la pertinence du segment extrait. Il est généralement calculé en combinant les probabilités issues du *Softmax* sur les positions de début et de fin de la réponse candidate.

**4. Comment le modèle localise-t-il la réponse dans le texte ?**  
La tête de *Question Answering* ajoutée au-dessus de BERT prédit pour chaque token du contexte deux probabilités distinctes : la probabilité que ce token soit le début de la réponse (`start_logits`) et la probabilité qu’il en soit la fin (`end_logits`). Le modèle sélectionne ensuite l’intervalle valide `[début, fin]` qui maximise la somme de ces deux scores.

**5. Quelle est la différence entre extraction et génération ?**  
* **QA extractif :** le modèle se contente de repérer et copier un passage existant dans le document source, ce qui garantit la fidélité au texte mais limite la formulation.
* **QA génératif :** utilisé par les modèles Décodeur ou Encoder-Decoder (comme T5 et GPT), le modèle synthétise l’information et rédige une réponse originale avec ses propres mots.

**6. Donner des exemples d’applications du Question Answering.**  
* Moteurs de recherche modernes (affichage direct d’une réponse courte en haut des résultats)
* Assistants de support client interrogeant une base de FAQ
* Analyse rapide de contrats juridiques ou de rapports médicaux
* Systèmes RAG (*Retrieval-Augmented Generation*)

---

## Partie 7 — Mini Projet : Désambiguïsation du mot « banque »

**1. Pourquoi le mot « banque » est-il ambigu ?**  
Le mot « banque » est un nom polysémique qui renvoie à plusieurs réalités très différentes selon le domaine : il peut désigner un établissement financier où l’on gère son argent, un banc de sable ou de poissons en géographie/biologie, le siège des joueurs dans certains jeux de hasard, ou encore une réserve de données ou d’organes (banque de sang, banque de données).

**2. Quel rôle joue le contexte dans la compréhension du sens ?**  
Pris isolément, le mot « banque » ne permet pas de trancher entre ses différentes significations. Ce sont les mots qui l’entourent (le champ lexical : *« virement »*, *« compte »*, *« crédit »* d’un côté ; *« données »*, *« sang »*, *« images »* de l’autre) qui orientent immédiatement l’interprétation et lèvent toute ambiguïté.

**3. Comment un modèle Transformer peut-il résoudre ce problème ?**  
Contrairement aux anciens modèles d’embeddings statiques (comme Word2Vec) qui attribuent un vecteur unique au mot « banque » quel que soit son emploi, un Transformer génère des **embeddings contextualisés**. Grâce à la *self-attention* bidirectionnelle, le vecteur de sortie du token « banque » intègre l’influence des mots voisins et se déplace dans l’espace vectoriel selon le sens utilisé.

**4. Quel type de données faut-il utiliser pour entraîner ce modèle ?**  
Il faut constituer un jeu de données annoté composé de phrases variées contenant le mot « banque » employé dans chacun de ses différents sens, chaque phrase étant associée à une étiquette correspondant au sens exact (par exemple : `0` = institution financière, `1` = réserve/stockage, `2` = géographie/nature). Les classes doivent être équilibrées pour éviter tout biais.

**5. Quelle architecture utiliseriez-vous (classification, embeddings, etc.) ?**  
Deux approches sont pertinentes :
1. Utiliser un encodeur francophone pré-entraîné (comme **CamemBERT**) suivi d’une couche de classification de séquence (*Sequence Classification*) fine-tunée sur notre corpus annoté.
2. Extraire uniquement le vecteur d’embedding contextuel à la position exacte du token « banque » et entraîner un classifieur léger (ou utiliser la similarité cosinus avec des phrases de référence) par-dessus.

**6. Comment évaluer les performances du modèle ?**  
On évalue le modèle sur un jeu de test indépendant à l’aide de métriques classiques de classification : l’**Accuracy** globale, mais surtout la **Précision**, le **Rappel** et le **F1-score par classe (macro-F1)** afin de vérifier que même les sens les plus rares du mot « banque » sont correctement identifiés, complétés par une matrice de confusion pour analyser les erreurs.

**7. Donner deux exemples de phrases avec des sens différents du mot « banque ».**  
* **Sens 1 (établissement financier) :** *« Je dois passer à la banque ce matin pour déposer un chèque et demander un relevé de compte. »*
* **Sens 2 (réserve / base de ressources) :** *« Notre équipe a constitué une banque de données de plusieurs milliers d’images pour entraîner le modèle de vision par ordinateur. »*

---

## Conclusion

**1. Que retenez-vous du fonctionnement des Transformers ?**  
L’architecture Transformer marque une rupture majeure en abandonnant le traitement séquentiel au profit d’une approche entièrement parallélisable reposant sur la *self-attention* et l’encodage positionnel. Chaque couche raffine progressivement la représentation de chaque token en tenant compte de ses relations avec l’ensemble de la séquence.

**2. Pourquoi l’attention est-elle un mécanisme clé ?**  
L’attention est au cœur de la performance des Transformers car elle permet au modèle de pondérer dynamiquement l’importance de chaque mot par rapport aux autres. Elle résout efficacement le problème des dépendances à longue distance et offre une interprétabilité précieuse sur les relations syntaxiques et sémantiques apprises.

**3. Quelle différence principale retenez-vous entre BERT et GPT ?** 
BERT est un encodeur bidirectionnel spécialisé dans la compréhension fine et l’analyse d’un texte existant (classification, extraction), alors que GPT est un décodeur unidirectionnel autorégressif conçu avant tout pour la prédiction séquentielle et la génération fluide de nouveaux textes.


**4. Quels sont les avantages de Hugging Face ?**  
L’écosystème Hugging Face simplifie considérablement le déploiement de modèles de NLP modernes. Il offre une API unifiée (pipeline, AutoTokenizer, AutoModel) permettant de charger en quelques lignes des milliers de modèles pré-entraînés, de réaliser du fine-tuning efficacement et d’accéder facilement à des jeux de données prêts à l’emploi.

