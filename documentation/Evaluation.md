# Recall and error rate

On the file_ranking package is present also a class for the erro evaluation, this class have just one function that give the variable that contain the class File_ranking() and a list of different paper it will return the value of the true positive, the false negative and the recall (base on the value of the head given: if the head is 10 and the paper is in the 10 most pertinent paper it will be considered as a true positive). from this in the main simpli calcolate the error rate with 1-recall. followin some example of recall and erro rate base on how the preprocessing of the corpus changes.

Test has been done taking the title as query on a sample of 2 000 papers with a head of 10. This type of test have not to been taken as ground thruth spercialy because some title can contain unique word that could advantage the ranking but it usefull to se how the reacall and error rate can change based on the preprocessing.

starting with some simple processing of the tokens like taking out english stop word, or taking out non alphabetic word:

```
tokanization -> lowercase -> only alphabetic string -> took out stop word:
recall@10: 74.5% | error rate: 25.5%

tokanization -> lowercase -> only alphabetic string:
recall@10: 74.0% | error rate: 26.0%

tokanization -> lowercase -> took out stop word:
recall@10: 85.5% | error rate: 14.5%

tokanization -> lowercase:
recall@10: 85.5% | error rate: 14.5%
```

Give that the besst one is the one where i take out only the stop words i will continue with that and try to add the lemmatization and stemming to see the difference also with this addition:

```
with lemmatizer:
recall@10: 86.4% | error rate: 13.6%

with stemmer:
recall@10: 85.8% | error rate: 14.2%
```

test done by value fetch in the 15 december 2026
