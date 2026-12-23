
# Compte Rendu de TP : Transformers avec Hugging Face (BERT & GPT)

* **Université :** Université de Nouakchott Al Aasriya — Master Intelligence Artificielle (NLPCV)
* **Module :** Module 1 — TP0
* **Étudiante :** Khadijetou Nouredine Sow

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
Pour une couche donnée et une seule séquence, le tenseur d’attention est généralement de dimension `(batch_size, num_heads, seq_len, seq_len)`. Si l’on observe une seule tête d’attention pour une phrase de longueur $N$, la matrice est tout simplement carrée de taille $N \times N$.

**3. Que représente chaque dimension ?**  
* `batch_size` : nombre de phrases traitées simultanément
* `num_heads` : nombre de têtes d’attention parallèles dans la couche (par exemple 12 sur BERT-base)
* `seq_len` (1re dimension) : tokens émetteurs de la requête (*Queries*)
* `seq_len` (2e dimension) : tokens cibles observés (*Keys*)

**4. Comment interpréter les scores d’attention ?**  
Chaque score est compris entre `0` et `1`, et la somme des scores sur une même ligne vaut `1`. Plus le score entre un mot A (ligne) et un mot B (colonne) est proche de `1`, plus le modèle accorde d’importance au mot B pour interpréter le sens du mot A dans ce contexte.

**5. Pourquoi certains mots ont plus d’importance que d’autres ?**  
