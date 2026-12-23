# Ticket Text Classification Report (Part C)

Data: `data/raw/tickets.csv`, 900 tickets, 6 categories. All numbers come from `python -m src.train_text`.

## 1. Text cleaning (`clean_text`, `preprocess` in `src/text.py`)

`clean_text` lowercases; removes web addresses, @mentions, #hashtags and order references (`order #ORD000123`); removes punctuation (apostrophes are dropped so `didn't` becomes `didnt`) and digits; and splits into word tokens (returns a list). `preprocess` also removes scikit-learn's English stop words and applies the Snowball (Porter2) stemmer.

Check: after `clean_text`, **900 of 900 tickets** contain no web address, mention, hashtag, order reference, punctuation or digit.

| ticket_id   | original                                                                                                           | clean_text                                                                                      | preprocess (stop words removed, stemmed)           |
|:------------|:-------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|:---------------------------------------------------|
| T0261       | incomplete order delivered, the raita is absent https://help.example.com/t/6474                                    | incomplete order delivered the raita is absent                                                  | incomplet order deliv raita absent                 |
| T0814       | kyc verification is stuck and I cannot continue @support #worstservice                                             | kyc verification is stuck and i cannot continue                                                 | kyc verif stuck continu                            |
| T0542       | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help               |
| T0161       | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                                                | got paneer instead of chicken wrong item delivered this is urgent                               | got paneer instead chicken wrong item deliv urgent |
| T0545       | I was promised a refund but nothing has come back to my account, very disappointed!!!                              | i was promised a refund but nothing has come back to my account very disappointed               | promis refund come account disappoint              |

### Stemming vs lemmatization (three corpus words where they differ)

| word         |   corpus count | stemming gives   | lemmatization gives   | corpus words sharing the stem   | corpus words sharing the lemma   |
|:-------------|---------------:|:-----------------|:----------------------|:--------------------------------|:---------------------------------|
| cancellation |             15 | cancel           | cancellation          | cancellation, cancelled         | cancellation                     |
| received     |             86 | receiv           | receive               | received                        | received                         |
| solution     |             83 | solut            | solution              | solution                        | solution                         |

5-fold cross-validated macro-F1 of the same TF-IDF + logistic regression using each technique (training part only):

|                                   |   CV macro-F1 mean |    std |
|:----------------------------------|-------------------:|-------:|
| stemming (chosen)                 |             0.9276 | 0.0189 |
| lemmatization                     |             0.9236 | 0.0185 |
| neither (stop words removed only) |             0.9307 | 0.0261 |

**Chosen: stemming.** On this corpus the three options score within one standard deviation of each other (about 0.03), so accuracy does not separate them; the choice rests on how well the technique suits routing. Routing only needs the *same* feature for related word forms, and readable words are not needed, so a rule-based stemmer is enough. It needs no part-of-speech tagging and no extra corpus download at run time, it is fast on every incoming ticket, and it merges the verb/noun forms that real customers use (delivered / delivery / delivering, cancelled / cancellation, refunded / refunds), which a lemmatizer given no POS tag often leaves apart (here, for example, `cancellation` and its relatives merge under stemming but not under lemmatization). The cost is non-words such as `deliv`, which does not matter for a classifier.

## 2. Bag of Words and TF-IDF (over all preprocessed tickets, description only)

Vocabulary size: **170** stems.

|                       | shape      |   zero cells % |
|:----------------------|:-----------|---------------:|
| Bag of Words (counts) | (900, 170) |          96.13 |
| TF-IDF (scikit-learn) | (900, 170) |          96.13 |

### `tfidf_manual(corpus, doc_index, term)`

tf = (count of the term in the document) / (total terms in the document); idf = ln(total documents / documents containing the term); result = tf x idf.

Ticket T0545 (row 0): "I was promised a refund but nothing has come back to my account, very disappointed!!!"

1. Preprocessed tokens: `['promis', 'refund', 'come', 'account', 'disappoint']` -> total terms = **5**
2. Count of `refund` in this ticket = **1**, so tf = 1 / 5 = **0.200000**
3. Total documents N = **900**; documents containing `refund` = **129**
4. idf = ln(900 / 129) = ln(6.976744) = **1.942582**
5. tf-idf = 0.200000 x 1.942582 = **0.388516**
6. `tfidf_manual(corpus, 0, 'refund')` returns **0.388516** (difference 0.0e+00, matches to at least four decimals).

Five highest-scoring terms of this ticket under `tfidf_manual`:

| term       |   tfidf_manual |
|:-----------|---------------:|
| come       |       0.716704 |
| promis     |       0.562682 |
| account    |       0.522548 |
| disappoint |       0.507943 |
| refund     |       0.388516 |

## 3. Class balance

| category              |   tickets |
|:----------------------|----------:|
| app_or_account        |       150 |
| food_quality          |       150 |
| late_delivery         |       150 |
| payment_failure       |       150 |
| refund_status         |       150 |
| wrong_or_missing_item |       150 |

The classes are perfectly balanced (150 each), so accuracy and macro-F1 are not distorted by class size.

## 4. Classifier 1: TF-IDF + logistic regression

Split: 80/20, `random_state=42`, stratified on category: 720 train / 180 test tickets (30 per class in test). The TF-IDF vectoriser is fitted inside the pipeline on training tickets only. Logistic regression uses default settings (`C=1.0`, `max_iter=1000`); nothing was tuned. 5-fold CV macro-F1 on the training part: 0.9276 (std 0.0189).

|                       |   precision |   recall |     f1 |   support |
|:----------------------|------------:|---------:|-------:|----------:|
| app_or_account        |      0.9032 |   0.9333 | 0.9180 |        30 |
| food_quality          |      1.0000 |   0.9333 | 0.9655 |        30 |
| late_delivery         |      0.9355 |   0.9667 | 0.9508 |        30 |
| payment_failure       |      0.9375 |   1.0000 | 0.9677 |        30 |
| refund_status         |      1.0000 |   0.9000 | 0.9474 |        30 |
| wrong_or_missing_item |      0.9355 |   0.9667 | 0.9508 |        30 |

**Test macro-F1: 0.9500** (accuracy 0.9500; 9 wrong of 180).

Confusion matrix (rows = true class, columns = predicted class; every row sums to 30):

|                             |   pred: app_or_account |   pred: food_quality |   pred: late_delivery |   pred: payment_failure |   pred: refund_status |   pred: wrong_or_missing_item |
|:----------------------------|-----------------------:|---------------------:|----------------------:|------------------------:|----------------------:|------------------------------:|
| true: app_or_account        |                     28 |                    0 |                     1 |                       1 |                     0 |                             0 |
| true: food_quality          |                      1 |                   28 |                     0 |                       0 |                     0 |                             1 |
| true: late_delivery         |                      1 |                    0 |                    29 |                       0 |                     0 |                             0 |
| true: payment_failure       |                      0 |                    0 |                     0 |                      30 |                     0 |                             0 |
| true: refund_status         |                      1 |                    0 |                     0 |                       1 |                    27 |                             1 |
| true: wrong_or_missing_item |                      0 |                    0 |                     1 |                       0 |                     0 |                            29 |

Saved to `models/ticket_tfidf_v1.pkl`.

## 5. Classifier 2: MiniLM sentence embeddings + PyTorch network

> **NOT RUN IN THIS BUILD.** The sentence encoder all-MiniLM-L6-v2 could not be loaded here (`ModuleNotFoundError: No module named 'sentence_transformers'`). It needs the `sentence-transformers` package and a one-time download of the model from the Hugging Face hub, neither of which was available in the build environment.
> The training code below is complete and tested on stand-in embeddings. Run `python -m src.train_text` once on a machine with internet access and this section, the comparison, the error analysis and the routing choice are filled in automatically with the real numbers.

Planned setup: embeddings `all-MiniLM-L6-v2` of `light_clean(ticket)` (384 columns, asserted); network `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`; `nn.CrossEntropyLoss` on raw logits; Adam, learning rate 0.001, weight decay 0.0001; 150 epochs, mini-batches of 32; the five-step loop (zero_grad, forward, loss, backward, step); loss recorded every 10 epochs.

## 6. Comparison, error analysis and routing choice

Test-set F1 per class and macro-F1:

|                       |   TF-IDF + LR |
|:----------------------|--------------:|
| app_or_account        |        0.9180 |
| food_quality          |        0.9655 |
| late_delivery         |        0.9508 |
| payment_failure       |        0.9677 |
| refund_status         |        0.9474 |
| wrong_or_missing_item |        0.9508 |
| **macro-F1**          |        0.9500 |

### Misclassified test tickets

Listed first for the better classifier (TF-IDF + LR); the other classifier's errors are added only if the first made fewer than five. Likely causes are found by checking each ticket for the top-15 cue stems (largest logistic-regression coefficients) of its true and predicted class.

| ticket_id   | ticket text                                                                                                                                                  | true                  | predicted (TF-IDF)    | wrong in    | likely cause                                                                                                                                                                                                                      |
|:------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| T0596       | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status         | wrong_or_missing_item | TF-IDF + LR | Second distracting complaint: the ticket has cue words of both the true class (cancel, money) and the predicted class (item, wrong) and an extra "also" clause; the model followed the wrong clause.                              |
| T0547       | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status         | payment_failure       | TF-IDF + LR | Second distracting complaint: the ticket has cue words of both the true class (process, receiv, refund) and the predicted class (declin, error, reduc, transact) and an extra "also" clause; the model followed the wrong clause. |
| T0514       | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status         | app_or_account        | TF-IDF + LR | Second distracting complaint: the ticket has cue words of both the true class (cancel, money) and the predicted class (app, cart, crash, open) and an extra "also" clause; the model followed the wrong clause.                   |
| T0177       | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice   | wrong_or_missing_item | late_delivery         | TF-IDF + LR | Second distracting complaint: the ticket has cue words of both the true class (packag) and the predicted class (forev) and an extra "also" clause; the model followed the wrong clause.                                           |
| T0744       | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART                                                          | food_quality          | app_or_account        | TF-IDF + LR | Second distracting complaint: the ticket has cue words of both the true class (hair, unhygien) and the predicted class (app, cart, crash, open) and an extra "also" clause; the model followed the wrong clause.                  |
| T0091       | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery         | app_or_account        | TF-IDF + LR | Weak signal: only forev points to late_delivery; the other words are generic or shared across classes, and an "also" clause adds another topic.                                                                                   |
| T0836       | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck                                        | app_or_account        | late_delivery         | TF-IDF + LR | Second distracting complaint: the ticket has cue words of both the true class (continu, kyc, verif) and the predicted class (forev) and an extra "also" clause; the model followed the wrong clause.                              |
| T0685       | the masala dosa was spilled everywhere and the packing was leaking, also the item I paid for is missing in the delivery order #ORD001101                     | food_quality          | wrong_or_missing_item | TF-IDF + LR | Second distracting complaint: the ticket has cue words of both the true class (leak, spill) and the predicted class (item, miss, paid) and an extra "also" clause; the model followed the wrong clause.                           |
| T0756       | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761                       | app_or_account        | payment_failure       | TF-IDF + LR | Vocabulary overlap: words like payment belong to payment_failure, and no strong app_or_account cue word is present (the "also" clause adds the other topic).                                                                      |

7 of the 9 listed errors contain cue words of two categories. The generator adds a complaint from another category to about 25 % of tickets, which is the main source of confusion; a single label cannot capture both complaints.

### Routing choice (made on the test set, a limitation: the test numbers are slightly optimistic for the winner)

**Chosen for Parts E and F: TF-IDF + LR.** only TF-IDF + LR was available in this build (macro-F1 0.9500); the choice is provisional until Classifier 2 is run. Rule fixed in advance: use the MLP only if it beats TF-IDF + LR by more than 0.01 macro-F1. TF-IDF + LR also starts instantly, needs no model download, scores a ticket in a few milliseconds on CPU, and its coefficients are easy to explain to care managers; the MLP needs the sentence encoder at run time.

`classify_ticket(text)` in `src/text.py` loads this classifier and returns `(category, confidence)`.
