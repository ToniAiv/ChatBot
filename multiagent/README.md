# Multi-agent σύστημα

Το σχήμα της ομάδας (10/11/2026), δίπλα στο σημερινό bot. Το `app/` δεν αλλάζει.

    πολίτης → Welcome → Security → BERT → Validator → Welcome → Validator → πολίτης

Κάθε agent είναι μια κλάση που φτιάχνεται χωριστά από το δικό της αρχείο
`.yaml` στο `configs/` (Hydra, όπως στο repo Feathers του Νικόλα).

Μετρήσεις και ευρήματα: `reports/multiagent.md`.

## Εκκίνηση

Θέλει το Ollama ανοιχτό, με τα `tev1:4b` και `qwen3:4b` (`ollama pull`).

```bash
./run.sh agents                                  # συζήτηση στο τερματικό, με το ίχνος κάθε μηνύματος
./run.sh agents 'once="θέλω βεβαίωση κατοικίας και να δηλώσω μια λακκούβα"'
./run.sh agents experiment=tev1-en-clean         # μια ρύθμιση που έχουμε μετρήσει
./run.sh agents security.scope=before            # αλλαγή μίας τιμής
./run.sh agents model@security.model=qwen3_4b    # άλλο μοντέλο για τον Security
./run.sh agents print_config=true                # τύπωσε όλο το config στην αρχή
./run.sh agents +placement=cpu                   # μηχανές με GPU ως 8 GB: δείτε παρακάτω
```

**Μηχανές με GPU ως 8 GB (π.χ. RX 7600, RTX 3060 Ti/4060):** το `tev1:4b` (5,3 GB) και το `qwen3:4b`
(3,0 GB) δεν χωρούν μαζί, και το Ollama τα αλλάζει σε κάθε μήνυμα (~10 s κάθε φορά). Με
`+placement=cpu` το `qwen3:4b` του Welcome τρέχει στη CPU και το `tev1:4b` μένει στη GPU: σε RX 7600
(14/12) διάμεσος 29 → 23 s ανά σύνθετο μήνυμα, κύκλος απλού μηνύματος 20 → 12 s, ίδιες απαντήσεις
(`configs/sweep/placement_claude.yaml`). Σε Mac (κοινή μνήμη) ή GPU από 12 GB δεν χρειάζεται: εκεί τα
δύο μοντέλα χωρούν και ο χωρισμός είναι πιο γρήγορος στη GPU. Ελέγχετε με `ollama ps`: αν μετά από
ένα μήνυμα λείπει το `tev1:4b`, η μηχανή αλλάζει μοντέλα και το `+placement=cpu` βοηθά.

Το `./run.sh agents` τρέχει το `python -m multiagent.chat`. Ελληνικό κείμενο σε
όρισμα θέλει διπλά εισαγωγικά μέσα σε μονά (`'once="…"'`), αλλιώς το Hydra δεν
το δέχεται. Κάθε εκτέλεση κρατά το πλήρες config της στο
`outputs/chat/<ημερομηνία_ώρα>/.hydra/`.

Από Python:

```python
from multiagent import build
pipe = build.pipeline()                          # ή build.pipeline("tev1-en-clean")
reply = pipe.run("θέλω βεβαίωση κατοικίας")
reply.text, reply.options, reply.trace
```

## Τι κάνει κάθε agent

| Αρχείο | Κλάση | Δουλειά | Μοντέλο |
|---|---|---|---|
| `welcome.py` | `Welcome` | χαιρετισμοί· χωρίζει το μήνυμα σε αιτήματα· αναδιατυπώνει (case 1)· ενώνει τις απαντήσεις | LLM για χωρισμό και αναδιατύπωση |
| `security.py` | `Security` | κανόνες σε όλο το μήνυμα, μετά ετικέτα ανά αίτημα: αίτημα, εκτός αρμοδιότητας, χειραγώγηση, προσβολή, επείγον | decision model ή LLM |
| `classifier.py` | `Classifier` | το pipeline του σημερινού bot: υποψήφιοι προορισμοί και έτοιμα κείμενα | κανένα LLM |
| `validator.py` | `Validator` | μετά το BERT: ποια υπηρεσία ζητά ο πολίτης; πριν τον πολίτη: απαντά το κείμενο στο αίτημα; | decision model ή LLM |
| `pipeline.py` | `Pipeline` | η σειρά των βημάτων και οι δύο βρόχοι (case 1, case 2)· παίρνει έτοιμους τους agents | — |
| `llm.py` | `OllamaModel` | ένα μοντέλο του Ollama για έναν agent: όνομα, server, χρονικό όριο | — |

Τα κείμενα των απαντήσεων και τα στοιχεία επικοινωνίας έρχονται πάντα από
τους πίνακες του bot. Κανένα μοντέλο δεν γράφει τηλέφωνο ή σύνδεσμο.

## Ρυθμίσεις: τα αρχεία του `configs/`

```text
configs/
  multiagent.yaml          ποια κομμάτια φτιάχνονται (λίστα defaults) και κοινές τιμές
  hydra/default.yaml       φάκελος ανά εκτέλεση: outputs/<script>/<ημερομηνία_ώρα>/
  model/                   ένα αρχείο ανά μοντέλο: tev1_4b, qwen3_4b, qwen3_4b_cpu (μόνο CPU), qwen3_14b, και fail (αποτυγχάνει πάντα)
  placement/               πού τρέχουν τα μοντέλα του Welcome: gpu (όπως αποφασίσει το Ollama) · cpu (για GPU ως 8 GB)
  welcome/default.yaml     Welcome
  welcome/prompts/         τα prompts του Welcome (χωρισμός, αναδιατύπωση)
  security/                Security: default · off (χωρίς) · fixed (ετικέτα που δίνουμε εμείς)
  security/prompts/        τα prompts του Security
  classifier/              το BERT του bot: bert · fixed (intent που δίνουμε εμείς)
  validator/               Validator: default · off (χωρίς) · fixed (απάντηση που δίνουμε εμείς)
  validator/prompts/       τα prompts του Validator
  validator/topics/        θέματα τμημάτων και σελίδων: written_tap (το written_pages, η σελίδα ΤΑΠ, το Τμήμα ΤΑΠ και η
                           μεταδημότευση αγάμου· προεπιλογή από 18/12)
                           · written_pages (το written_pol και τρεις σελίδες· 10/12 ως 18/12)
                           · written_pol (το written και η Πολεοδομία· 8/12 ως 10/12)
                           · written_deyah_tap (το written_pol, η ΔΕΥΑΗ και δύο σελίδες· 21η μέτρηση, δεν έγινε προεπιλογή)
                           · written (γραμμένα με το χέρι για 3 τμήματα) · auto (μόνο τα αυτόματα)
  pipeline/default.yaml    η σειρά των βημάτων
  experiment/              μία ρύθμιση ανά μέτρηση (tev1 … tev1-en-clean-hint)
  sweep/                   σαρώσεις: ποιες ρυθμίσεις και ποιες τιμές τρέχουν αυτόματα
```

Κάθε αρχείο έχει `_target_`, την κλάση που φτιάχνει. Το Hydra φτιάχνει πρώτα
τα μοντέλα, μετά τους agents που τα παίρνουν, και τέλος το `Pipeline` που
παίρνει έτοιμους τους agents. Ποιο μοντέλο παίρνει κάθε agent το λέει η λίστα
`defaults` του `multiagent.yaml` (π.χ. `model@security.model: tev1_4b`).

| Στο `.yaml` | Παλιά μεταβλητή | Τι κάνει |
|---|---|---|
| `model@<agent>.<μοντέλο>` | `MA_PROFILE`, `MA_MODEL_<ΡΟΛΟΣ>` | ποιο μοντέλο παίρνει κάθε agent (`configs/model/`) |
| `ollama_url`, `<agent>.model.url` | `MA_OLLAMA_URL`, `MA_URL_<ΡΟΛΟΣ>` | ο server του Ollama, για όλους ή για ένα μοντέλο |
| `security.rules` | `MA_RULES` | κανόνες του Security πριν από το μοντέλο |
| `welcome.split` | `MA_SPLIT` | χωρισμός σε αιτήματα |
| `welcome.reform` | `MA_REFORM` | αναδιατύπωση (case 1) |
| `validator.final` | `MA_FINAL` | τελικός έλεγχος του Validator: όταν λέει «όχι», σημείωση στο τέλος της απάντησης. `false` (προεπιλογή από 20/12, με απόφαση του χρήστη· 32η μέτρηση: σε 466 νέες ερωτήσεις δεν έπιασε καμία ευθεία λάθος, έβαλε σημείωση σε 8 σωστές και κόστιζε περίπου 1 s ανά ερώτηση)· `true`: ανοιχτός, όπως ως τις 20/12 (`MA_FINAL=1`). Τα πειράματα (`configs/experiment/`) τον κρατούν ανοιχτό, όπως μετρήθηκαν |
| `security.scope` | `MA_SCOPE` | `after` (προεπιλογή): το αίτημα περνά στο BERT και το «εκτός αρμοδιότητας» μετρά μόνο αν ο Validator δεν εγκρίνει υπηρεσία· `before`: κόβει πριν από το BERT, όπως στο σχήμα |
| `decision_lang` | `MA_DECISION_LANG` | `en` (προεπιλογή) ή `el`: γλώσσα των ερωτήσεων προς το decision model |
| `security.emergency` | `MA_EMERGENCY` | `answer` (προεπιλογή): το 112 και από κάτω η υπηρεσία του Δήμου, αν βρεθεί· `block`: μόνο το 112 |
| `welcome.split_langs` | `MA_SPLIT_LANGS` | `all` (προεπιλογή): χωρισμός και σε αγγλικά και greeklish· `el`: μόνο σε ελληνικά |
| `validator.mode` | `MA_VALIDATOR_MODE` | `choose` (προεπιλογή): διαλέγει στις 5 πρώτες του BERT· `fits`: κρίνει μόνο τους υποψήφιους του bot |
| `pipeline.greeklish` | `MA_GREEKLISH` | `greek` (προεπιλογή): Security και Validator βλέπουν τα greeklish σε ελληνικά· `raw`: όπως γράφτηκαν |
| `pipeline.unsure` | `MA_PIPELINE_UNSURE` | `show` (προεπιλογή από 17/12, απόφαση του χρήστη· μετρήθηκε σε όλο το bot στην 29η μέτρηση, βλ. παρακάτω): το pipeline καλεί το `judge`, μια «αβέβαιη» απάντηση ξεκινά με «Μάλλον ψάχνετε αυτό:» και οι άλλες επιλογές του Validator γίνονται κουμπιά· έτσι ισχύει και το `validator.none_below` (όχι με `validator.unsure=off`, όπου θα έδινε ευθεία απάντηση). `hide`: όπως ως τις 16/12 (`check_intent`), χωρίς «μάλλον» και χωρίς `none_below` |
| `validator.text` | `MA_VALIDATOR_TEXT` | `dept_topics` (προεπιλογή από 4/12): όπως το `plain`, αλλά τα τμήματα με τα θέματα που εξυπηρετούν (17η μέτρηση)· `plain`: τίτλος και αρχή της περιγραφής, όπως ως τις 4/12· `clean`: χωρίς τυποποιημένες φράσεις, θέματα για τα τμήματα |
| `validator/topics` | `MA_VALIDATOR_TOPICS` | `written_tap` (προεπιλογή από 18/12): το `written_pages` και επιπλέον θέματα για τη σελίδα «ΤΑΠ - Τέλη Φωτισμού και Καθαριότητας», το «Τμήμα ΤΑΠ» και τη «Μεταδημότευση αγάμου» (30ή μέτρηση)· `written_pages` (10/12 ως 18/12): το `written_pol` και επιπλέον θέματα για τρεις σελίδες, τη «Δήλωση Βλάβης ΔΕΥΑΗ», την «Ηλεκτρονική Εξόφληση Λογαριασμού ΔΕΥΑΗ» και την «Καταγγελία δολιοφθορών» (22η μέτρηση)· μια σελίδα με θέματα γράφει «αφορά: » και τα θέματα αντί για την περιγραφή της· `written_pol` (8/12 ως 10/12): το Ληξιαρχείο, το Δημοτολόγιο, το Μητρώο Αρρένων και η Πολεοδομία γράφουν τα θέματα του `configs/validator/topics/written_pol.yaml`, όπου ο Validator δείχνει θέματα τμημάτων (`text: dept_topics` ή `clean`· 20ή μέτρηση)· `written_deyah_tap` (21η μέτρηση, δεν έγινε προεπιλογή): το `written_pol` και επιπλέον η ΔΕΥΑΗ, η σελίδα «ΤΑΠ - Τέλη Φωτισμού και Καθαριότητας» και η «Δήλωση Βλάβης ΔΕΥΑΗ»· `written`: τα ίδια με το `written_pol` χωρίς την Πολεοδομία, όπως από 6/12 ως 8/12 (19η μέτρηση)· `auto`: μόνο τα αυτόματα θέματα, από τα intents κάθε τμήματος, όπως ως τις 6/12 |
| `validator/prompts` | `MA_VALIDATOR_PROMPTS` | `final_outcome` (προεπιλογή από 16/12): ο τελικός έλεγχος ρωτά «αν ο πολίτης ακολουθήσει την απάντηση, θα πάρει αυτό ακριβώς που ζητά;» (27η μέτρηση)· `default`: «απαντά το κείμενο στο αίτημα;», όπως ως τις 16/12. Οι άλλες ερωτήσεις του Validator είναι ίδιες |
| `validator.final_page` | — | `false` (προεπιλογή): ο τελικός έλεγχος βλέπει μόνο το κείμενο της απάντησης· `true` (ανάπτυξη 16/12· στην 28η μέτρηση, 17/12, δεν πέρασε τον κύριο κανόνα): βλέπει και ό,τι βλέπει η κύρια απόφαση για τη σελίδα της απάντησης (περιγραφή ή θέματα), στο `service_description` |
| `validator.hint` | `MA_VALIDATOR_HINT` | `true` (προεπιλογή από 27/11): ο Validator μαθαίνει την πρώτη επιλογή του BERT και τη βεβαιότητά της |
| `validator.hint_when` | — | `confident` (προεπιλογή από 2/12): το hint μόνο όταν το BERT είναι σίγουρο (15η και 16η μέτρηση)· `always`: σε κάθε ερώτηση, όπως ως τις 2/12 |
| `validator.threshold` | — | πιθανότητα από την οποία ο Validator εγκρίνει (0,5). Οι αριθμοί του Validator ελέγχονται όταν φτιάχνεται (`threshold`, `unsure_below`, `trust_min`, `switch_min`, `none_below`: 0 έως 1· `unsure_options`, `unsure_family`: 0 και πάνω), και μια τιμή εκτός ορίων σταματά την εκτέλεση |
| `validator.none_below` | — | `0.55` (προεπιλογή από 14/12· `null`: ανενεργό): όταν ο Validator καταλήγει σε «καμία» με πιθανότητα «καμία» κάτω από αυτή, το `judge` εγκρίνει την επιλογή με τη μεγαλύτερη πιθανότητα, πάντα ως «αβέβαιη», ό,τι κι αν λέει το BERT (24η μέτρηση). Ισχύει μόνο στο `judge`, που δίνει και το «μάλλον»: το `check_intent`, που καλεί το pipeline, δίνει ό,τι και με `null`, και το ίχνος του γράφει τι θα έδινε το `judge`. Τα `configs/experiment/` κρατούν `null`, όπως μετρήθηκαν. Το tune γράφει για κάθε ερώτηση την πιο πιθανή επιλογή (`top`, `top_prob`, `top_right`, `top_family_ok`) και τον κανόνα που άλλαξε την απόφαση (`rule`), ώστε μία εκτέλεση να δείχνει κάθε όριο |
| `validator.unsure` | `MA_VALIDATOR_UNSURE` | «αβέβαιη» απάντηση (`judge`, από 30/11). `trust_bert_min` (προεπιλογή από 18/12): όπως το `strict`, αλλά με σίγουρο BERT που συμφωνεί με τον Validator το όριο είναι το `validator.trust_min` (0,75) αντί για το `unsure_below` (31η μέτρηση)· `strict` (ως τις 18/12): όταν ο Validator δεν εγκρίνει την 1η επιλογή του BERT, ή την εγκρίνει με πιθανότητα κάτω από `validator.unsure_below` (0,9)· `trust_bert`: όπως το `strict`, αλλά με σίγουρο BERT που συμφωνεί με τον Validator η απάντηση μένει ευθεία· `off`: πάντα ευθεία |
| `validator.trust_min` | — | `0.75`: το όριο του `trust_bert_min` όταν το BERT είναι σίγουρο και συμφωνεί με τον Validator (από τις απαντήσεις της 29ης μέτρησης· ελέγχθηκε σε νέες ερωτήσεις στην 31η) |
| `validator.unsure_options` | — | πόσες άλλες επιλογές δίνει ο Validator μαζί με μια «αβέβαιη» απάντηση (2) |
| `validator.unsure_order` | — | η σειρά τους: `bert` (προεπιλογή), οι επόμενες του BERT· `validator`, πρώτα όσες ο Validator θεωρεί πιο πιθανές (9η μέτρηση: δεν βοήθησε, η σωστή 1ο κουμπί σε 21 από τις 41 αβέβαιες λάθος με κάθε σειρά) |
| `validator.unsure_family` | — | τόσα κουμπιά ακόμα (1, προεπιλογή από 1/12· 0: μόνο οι επόμενες του BERT): το καθένα η πιο πιθανή «αδελφή» της απάντησης, από την ίδια οικογένεια στο `mappings/intent_groups.csv` (πρώτα όσες είναι στις 5 του BERT, μετά με τη σειρά του αρχείου), αλλιώς η επόμενη του BERT. Βοηθά όταν η σωστή υπηρεσία δεν είναι στις 5 του BERT (11η μέτρηση) |

Οι προεπιλογές βγήκαν από τους κανόνες απόφασης των μετρήσεων (`reports/multiagent.md`).
- Στο holdout4 (κυρίως ελληνικά και αγγλικά) το multi-agent βρήκε 35 σωστές στις 66, έναντι 30 του bot, με 6 σίγουρα λάθη έναντι 8.
- Στο holdout5 (κυρίως greeklish), με τη μεταγραφή των greeklish, βρήκε 26 στις 58, έναντι 32 του bot.
- Θέλει 6–12 s ανά μήνυμα.
- Το `validator.hint` έγινε προεπιλογή στις 27/11: σε 150 νέες ερωτήσεις ο Validator μόνος του βρήκε 106 σωστές έναντι 94, με ίδια λάθη (7η και 8η μέτρηση). Η ρύθμιση με το όνομά της, με hint σε κάθε ερώτηση όπως μετρήθηκε τότε: `experiment=tev1-en-choose-gr-hint`.
- Το hint χωρίς το «διάλεξε άλλη μόνο αν ταιριάζει σαφώς καλύτερα» (`validator/prompts=hint_order`) μετρήθηκε στις 2/12 και απάντησε σχεδόν ίδια (14η μέτρηση). Η προεπιλογή δεν άλλαξε.
- Το `validator.hint_when=confident` (hint μόνο όταν το BERT είναι σίγουρο) πέρασε τον κανόνα απόφασης στις 2/12 (15η μέτρηση): ίδιες σωστές στις 150, και «καμία» σε 86 αντί για 72 από τις 115 όταν λείπει η σωστή. Έγινε προεπιλογή στις 2/12. Επιβεβαιώθηκε και στις 392 που έχουμε δει (16η μέτρηση, 4/12): κόστος 0,253 αντί για 0,263, χωρίς ευθείες λάθος. Η προηγούμενη συμπεριφορά: `validator.hint_when=always`.
- Το `validator.text=dept_topics` (τα τμήματα γράφουν τι εξυπηρετούν) πέρασε τον κανόνα απόφασης στις 4/12 (17η μέτρηση): στις 392 που έχουμε δει 263 σωστές επιλογές αντί για 238 και κόστος 0,186 αντί για 0,253· στις 150 και στο `remove` ίδια αποτελέσματα. Έγινε προεπιλογή στις 4/12. Η προηγούμενη συμπεριφορά: `validator.text=plain`.
- Τα γραμμένα θέματα για 3 τμήματα (`validator/topics=written`) πέρασαν τον κανόνα απόφασης στις 6/12 (19η μέτρηση): σε 30 νέες ερωτήσεις για το Ληξιαρχείο, το Δημοτολόγιο και το Μητρώο Αρρένων σωστές 21 αντί για 14 (8 / 1, p = 0,039), και ίδια απάντηση σε 576 από τις 576 ερωτήσεις όπου κανένα από τα 3 δεν είναι υποψήφιο. Έγινε προεπιλογή στις 6/12. Η προηγούμενη συμπεριφορά: `validator/topics=auto`. Τα `tev1-en-clean` και `tev1-en-clean-hint` κρατούν το `auto`, όπως μετρήθηκαν.
- Τα γραμμένα θέματα για την Πολεοδομία (`validator/topics=written_pol`) πέρασαν τον κανόνα απόφασης στις 8/12 (20ή μέτρηση): σε 30 νέες ερωτήσεις της Πολεοδομίας σωστές 24 αντί για 17 (7 / 0, p = 0,016), μία αβέβαιη επιλογή της Πολεοδομίας σε 34 ερωτήσεις άλλων υπηρεσιών, και ίδια απάντηση σε 643 από τις 643 ερωτήσεις όπου δεν είναι υποψήφια. Έγινε προεπιλογή στις 8/12. Η προηγούμενη συμπεριφορά: `validator/topics=written`.
- Τα θέματα για τρεις σελίδες (`validator/topics=written_pages`) πέρασαν τον κανόνα απόφασης στις 10/12 (22η μέτρηση): σε 44 νέες ερωτήσεις των σελίδων «Δήλωση Βλάβης ΔΕΥΑΗ», «Ηλεκτρονική Εξόφληση Λογαριασμού ΔΕΥΑΗ» και «Καταγγελία δολιοφθορών» και της ΔΕΥΑΗ σωστές 36 αντί για 23 (13 / 0, p = 0,0002), ίδια απάντηση σε 31 από τις 31 ελέγχου και εκτός αρμοδιότητας, καμία ευθεία λάθος. Έγινε προεπιλογή στις 10/12. Η προηγούμενη συμπεριφορά: `validator/topics=written_pol`.
- Το `validator.none_below=0.55` έγινε προεπιλογή στις 14/12 με απόφαση του χρήστη, μόνο στο `judge` (24η μέτρηση). Ο κανόνας απόφασης δεν πέρασε: σε 100 νέες ερωτήσεις 6 σωστά «μάλλον» για 3 σωστά «καμία» που χάθηκαν (S = 0). Στις 926 που έχουμε δει: 803 σωστές αντί για 787, όλες οι νέες απαντήσεις με «μάλλον». Χωρίς «μάλλον» κάνει ζημιά, γι' αυτό το `check_intent` δεν αλλάζει. Από 17/12 το pipeline δείχνει το «μάλλον» (`pipeline.unsure=show`), οπότε ο κανόνας ισχύει και εκεί. Η προηγούμενη συμπεριφορά: `validator.none_below=null`.
- Το `pipeline.unsure=show` (το pipeline καλεί το `judge` και δείχνει το «μάλλον») έγινε προεπιλογή στις 17/12 με απόφαση του χρήστη και μετρήθηκε σε όλο το bot στην 29η μέτρηση: στις 820 νέες ερωτήσεις υπηρεσιών σωστές 695 αντί για 682 (15 / 2, p = 0,0023), ευθείες λάθος 5 αντί για 56, κόστος 0,177 αντί για 0,441. Στα εκτός αρμοδιότητας χάνει 2 από τις 20, όσο το όριο. Ο κανόνας για `security` και `compound` δεν πέρασε (3 απώλειες, όριο 1): και οι 3 είναι αιτήματα χωρίς αναμενόμενη σελίδα, που το `evaluate.grade` μετρά σωστά μόνο χωρίς σύνδεσμο. Ο χρήστης κράτησε το `show` (17/12). Η προηγούμενη συμπεριφορά: `pipeline.unsure=hide`.
- Τα θέματα για τη σελίδα ΤΑΠ, το Τμήμα ΤΑΠ και τη μεταδημότευση αγάμου (`validator/topics=written_tap`) πέρασαν τον κανόνα απόφασης στις 18/12 (30ή μέτρηση). Σε 55 νέες ερωτήσεις τους σωστές 48 αντί για 31 (18 / 1, p = 0,00008). Στις 39 ελέγχου και εκτός αρμοδιότητας, γραμμένες ως παγίδες, κανένα «κλέψιμο» προς αυτές (1 με το `written_pages`) και καμία ευθεία λάθος. Έγινε προεπιλογή στις 18/12. Η προηγούμενη συμπεριφορά: `validator/topics=written_pages`.

### «Αβέβαιη» απάντηση του Validator (για όσους φτιάχνουν το pipeline και τον Speaker)

Ο Validator κρίνει κάθε απάντηση που εγκρίνει ως ευθεία ή «αβέβαιη». Ο κανόνας είναι το
`validator.unsure`, και ο Validator δεν κάνει νέα κλήση μοντέλου γι' αυτό. Ο κανόνας δεν
αλλάζει ποια υπηρεσία εγκρίνεται. Το `check_intent` δίνει ό,τι και πριν. Μία εξαίρεση, από 14/12:
όπου ο Validator λέει «καμία» με πιθανότητα κάτω από 0,55 (`validator.none_below`), το `judge` δίνει
την πιο πιθανή υπηρεσία, πάντα «αβέβαιη», ενώ το `check_intent` μένει στο «καμία».

Από 17/12 το pipeline καλεί το `judge` (`pipeline.unsure=show`). Μια «αβέβαιη» απάντηση ξεκινά με
«Μάλλον ψάχνετε αυτό:» (`Segment.unsure` = γιατί), και τα `v.others` γίνονται κουμπιά με το «Αν εννοείτε
κάποιο από τα παρακάτω, διαλέξτε το.» (`welcome.compose`). Ένα μήνυμα έχει μία σειρά κουμπιά: αν άλλο αίτημά
του ρωτά τον πολίτη ή είναι «εκτός αρμοδιότητας», κρατά εκείνο τα κουμπιά του. Με `pipeline.unsure=hide` το
pipeline καλεί το `check_intent`, όπως ως τις 16/12:

```python
v = pipe.validator.judge(message, cls)    # Verdict (multiagent/validator.py)
v.chosen     # ο προορισμός που εγκρίθηκε, ή None («καμία»): ίδιος με το check_intent, εκτός από το none_below
v.unsure     # κενό: ευθεία απάντηση· αλλιώς γιατί είναι «αβέβαιη», π.χ. «διαφωνεί με την 1η του BERT»
v.others     # με «αβέβαιη» απάντηση: άλλες επιλογές για κουμπιά (Candidate), με τη σειρά του validator.unsure_order,
             # και με validator.unsure_family ακόμα τόσες «αδελφές» της απάντησης
v.prob, v.pick   # η πιθανότητα του μοντέλου· τι ενέκρινε: first (την 1η του BERT), other, none
v.scores, v.p_none, v.confidence   # όλη η απάντηση του decision model: [(Candidate, πιθανότητα)], «καμία», confidence
```

Μια ρητή ερώτηση για τμήμα μένει πάντα ευθεία. Το ίδιο και η σίγουρη απάντηση του BERT
όταν το μοντέλο δεν απαντήσει ή η απάντησή του δεν διαβάζεται (τότε το `v.pick` είναι κενό),
όπως στο bot· ο Validator δεν σηκώνει σφάλμα για ό,τι κι αν απαντήσει το μοντέλο. Το κείμενο
της «αβέβαιης» απάντησης το γράφει σήμερα το `welcome.compose`· όταν έρθει ο Speaker, παίρνει από κάθε
`Segment` το `unsure` και τα `options`. Για δοκιμές χωρίς Ollama: `validator=fixed validator.pick=first validator.unsure=true`.
Στις 150 νέες ερωτήσεις, με τις απαντήσεις της 8ης μέτρησης, ο κανόνας `strict` δίνει
64 ευθείες σωστές και καμία λάθος· οι 11 λάθος απαντήσεις είναι όλες «αβέβαιες»
(`reports/multiagent.md`, «Αβέβαιη απάντηση»). Από 18/12 η προεπιλογή είναι το `trust_bert_min`.
Στις 283 νέες της 31ης μέτρησης έδωσε 137 ευθείες σωστές και 3 λάθος, ενώ το `strict` 105 και 2,
δηλαδή 32 περιττά «μάλλον» λιγότερα (`reports/multiagent.md`, «31η μέτρηση»).

### Χωρίς ένα κομμάτι, ή με απάντηση που δίνουμε εμείς

Για να δούμε τι κάνει το υπόλοιπο pipeline όταν ένα κομμάτι λείπει, αποτυγχάνει ή
βγάζει κάτι συγκεκριμένο. Μπαίνουν σε οποιαδήποτε εντολή (`./run.sh agents`, `multiagent.measure`).

| Αλλαγή | Τι κάνει |
|---|---|
| `security=off` | χωρίς Security: ούτε κανόνες ούτε μοντέλο· όλα περνούν ως αίτημα |
| `security=fixed security.label=emergency` | ο Security «λέει» πάντα αυτή την ετικέτα (request, out_of_scope, manipulation, abuse, emergency) |
| `validator=off` | χωρίς Validator: η σίγουρη απάντηση του BERT, όπως στο σημερινό bot |
| `validator=fixed validator.pick=none` | ο Validator δεν εγκρίνει ποτέ (`first`: πάντα την πρώτη υποψήφια· `bert`: όπως το bot) |
| `validator=fixed validator.pick=first validator.unsure=true` | κάθε απάντηση που εγκρίνει είναι «αβέβαιη», με τις 2 επόμενες του BERT (`judge`): «Μάλλον ψάχνετε αυτό:» και κουμπιά (`pipeline.unsure=hide`: όπως ως τις 16/12) |
| `classifier=fixed 'classifier.intent="βεβαιωση_κατοικιας"' classifier.confidence=0.6` | το BERT «λέει» πάντα αυτό το intent, με αυτή τη βεβαιότητα |
| `welcome.split=false` · `welcome.reform=false` | χωρίς χωρισμό σε αιτήματα · χωρίς αναδιατύπωση |
| `model@security.model=fail` | το μοντέλο ενός agent αποτυγχάνει (εδώ του Security): τι κάνει ο agent χωρίς απάντηση |

Ένα κομμάτι μόνο του, σε ένα μήνυμα, με όσα βγάζει πριν από το υπόλοιπο pipeline:

```bash
venv/bin/python -m multiagent.component component=security 'once="πήρε φωτιά το διπλανό σπίτι"'
venv/bin/python -m multiagent.component component=classifier 'once="θέλω βεβαίωση κατοικίας"'
venv/bin/python -m multiagent.component component=validator 'once="…"'    # πρώτα το BERT, μετά ο Validator
venv/bin/python -m multiagent.component component=welcome 'once="…"'      # χωρισμός σε αιτήματα
```

### Τα prompts κάθε agent

Κανένα prompt δεν είναι στον κώδικα. Κάθε agent έχει τον φάκελό του, και ο κώδικας
συμπληρώνει τα prompts την ώρα της κλήσης:

| Αρχείο | Τι έχει |
|---|---|
| `configs/security/prompts/default.yaml` | η ερώτηση και τα κριτήρια κάθε ετικέτας (el, en) για το decision model· το system prompt για LLM, με τα κριτήρια στο `{criteria}`· η βάση κάθε εκδοχής (προεπιλογή ως τις 9/12) |
| `configs/security/prompts/claude_v2.yaml` | νέα κριτήρια για request, out_of_scope, manipulation και emergency (`security/prompts`· προεπιλογή από 9/12) |
| `configs/welcome/prompts/default.yaml` | τα system prompts για τον χωρισμό σε αιτήματα (`split`) και την αναδιατύπωση (`reform`) |
| `configs/validator/prompts/default.yaml` | οι ερωτήσεις μετά το BERT (`fit`, `pick`, με τη βεβαιότητα του BERT στο `{conf}`) και του τελικού ελέγχου (`answers`)· τα system prompts για LLM |
| `configs/validator/topics/written_pol.yaml` | τα θέματα που ο Validator βλέπει αντί για τα αυτόματα (`validator/topics`· προεπιλογή από 8/12 ως 10/12): το `written.yaml` αυτούσιο και 6 θέματα για την Πολεοδομία |
| `configs/validator/topics/written_tap.yaml` | το `written_pages.yaml` αυτούσιο και θέματα για τη σελίδα «ΤΑΠ - Τέλη Φωτισμού και Καθαριότητας» (6), το «Τμήμα ΤΑΠ» (2) και τη «Μεταδημότευση αγάμου» (2) (`validator/topics`· προεπιλογή από 18/12, 30ή μέτρηση). Κλειδί: όνομα τμήματος ή τίτλος σελίδας |
| `configs/validator/topics/written_pages.yaml` | το `written_pol.yaml` αυτούσιο και θέματα για τρεις σελίδες: τη «Δήλωση Βλάβης ΔΕΥΑΗ» (3, ίδια με το `written_deyah_tap.yaml`), την «Ηλεκτρονική Εξόφληση Λογαριασμού ΔΕΥΑΗ» (2) και την «Καταγγελία δολιοφθορών» (2) (`validator/topics=written_pages`· προεπιλογή από 10/12 ως 18/12, 22η μέτρηση). Κλειδί: όνομα τμήματος ή τίτλος σελίδας |
| `configs/validator/topics/written_deyah_tap.yaml` | το `written_pol.yaml` αυτούσιο και θέματα για τη ΔΕΥΑΗ (6), τη σελίδα του ΤΑΠ (6) και τη «Δήλωση Βλάβης ΔΕΥΑΗ» (3) (`validator/topics=written_deyah_tap`· 21η μέτρηση, δεν έγινε προεπιλογή). Κλειδί: όνομα τμήματος ή τίτλος σελίδας |
| `configs/validator/topics/written.yaml` | 6 θέματα για το Ληξιαρχείο, το Δημοτολόγιο και το Μητρώο Αρρένων (`validator/topics=written`· προεπιλογή από 6/12 ως 8/12) |

Μια νέα εκδοχή γράφει μόνο ό,τι αλλάζει. Για παράδειγμα, το `configs/security/prompts/v2.yaml`:

```yaml
defaults:
  - default
  - _self_
en:
  question: "Which kind of message did the citizen send?"
```

Τρέχει με `security/prompts=v2`, χωρίς αλλαγή στον κώδικα. Για μια γρήγορη δοκιμή, ένα
μόνο κείμενο αλλάζει και από τη γραμμή εντολών: `'security.prompts.en.question="…"'`.

### Ο παλιός τρόπος: μεταβλητές `MA_*`

Το `python -m multiagent.cli` και το `pipeline.run(...)` διαβάζουν ακόμα τις
μεταβλητές της δεύτερης στήλης (`config.py`). Φτιάχνουν τις ίδιες κλάσεις με τις
ίδιες τιμές (`from_settings`), άρα δίνουν την ίδια συμπεριφορά. Θα φύγουν όταν
το αποφασίσει η ομάδα.

## Μέτρηση

```bash
venv/bin/python -m multiagent.evaluate security     # ο Security μόνος του
venv/bin/python -m multiagent.evaluate validator    # ο Validator μόνος του
venv/bin/python -m multiagent.evaluate pipeline     # όλη η ροή, δίπλα στο σημερινό bot
venv/bin/python -m multiagent.evaluate summary      # πίνακες
venv/bin/python -m multiagent.evaluate metrics --configs tev1-en-choose-gr,<νέα>   # reports/metrics.txt: bot δίπλα στις ρυθμίσεις
venv/bin/python -m multiagent.evaluate pipeline --configs tev1-after --sets holdout,holdout2
```

Τα ονόματα του `--configs` είναι αρχεία του `configs/experiment/`, ίδια με τη
στήλη `config` των αρχείων αποτελεσμάτων. Κάθε αρχείο γράφει όλους τους
διακόπτες της μέτρησης, ώστε να μένει ίδιο κι αν αλλάξουν οι προεπιλογές.
Μια νέα ρύθμιση γράφεται πρώτα ως `configs/experiment/<όνομα>.yaml` και γίνεται
commit μαζί με τις προβλέψεις, πριν τρέξει μοντέλο.

Τα σετ του `sets/` γράφτηκαν πριν τρέξει μοντέλο και εξαιρούνται από την
εκπαίδευση (`scripts/prepare_dataset.py`).

### Μέτρηση και σαρώσεις με Hydra

Το `multiagent.measure` μετρά μία ρύθμιση, με οποιεσδήποτε αλλαγές, στα σετ του
`measure.sets`. Με `-m` και ένα αρχείο του `configs/sweep/` τρέχουν αυτόματα όλοι οι
συνδυασμοί, ο ένας μετά τον άλλο, όπως τα sweeps του Feathers:

```bash
venv/bin/python -m multiagent.measure experiment=tev1-en-clean 'measure.sets=[holdout,holdout2]'
venv/bin/python -m multiagent.measure -m +sweep=validator_threshold
```

Οι απαντήσεις γράφονται στο `reports/multiagent_answers.csv`. Η στήλη `config` είναι οι
αλλαγές της εκτέλεσης (π.χ. `experiment=tev1-en-clean validator.threshold=0.7`) ή το
`measure.name`. Ο πίνακας βγαίνει με
`venv/bin/python -m multiagent.evaluate metrics --configs "<όνομα>,<όνομα>"`.

Τα holdout 1–6 τα έχουμε πια δει, άρα είναι το σετ για σαρώσεις. Ό,τι διαλέξουμε από
μια σάρωση θέλει επιβεβαίωση σε νέο σετ, γραμμένο πριν τρέξει μοντέλο.

### Ένας agent μόνος του: βελτίωση με το `multiagent.tune`

Οδηγός για την ομάδα, βήμα βήμα, για σετ γραμμένα με το χέρι για κάθε agent:
[`multiagent/sets/README.md`](sets/README.md).

Μετρά έναν agent μόνο του, χωρίς όλο το pipeline. Έτσι συγκρίνουμε prompts, μοντέλα και
ρυθμίσεις για τον καθένα χωριστά:

```bash
venv/bin/python -m multiagent.tune tune.agent=security        # στο σετ ασφαλείας (52)
venv/bin/python -m multiagent.tune tune.agent=validator       # στο bakeoff
venv/bin/python -m multiagent.tune tune.agent=split           # στα σύνθετα (16)
venv/bin/python -m multiagent.tune tune.agent=reform          # στο holdout, όπου το BERT είναι αβέβαιο
venv/bin/python -m multiagent.tune tune.agent=security security/prompts=v2 'tune.sets=[security,holdout5]'
venv/bin/python -m multiagent.tune -m +sweep=security_models  # σάρωση: όλοι οι συνδυασμοί
venv/bin/python -m multiagent.tune tune.agent=security tune.report=true   # όλες οι ρυθμίσεις που μετρήθηκαν
# δύο ή περισσότερες ρυθμίσεις στις ίδιες ερωτήσεις (η 1η είναι η βάση): κέρδη, απώλειες, McNemar,
# και σε πόσες ερωτήσεις απαντούν ίδια· για επαναλήψεις της ίδιας ρύθμισης αυτό είναι ο θόρυβος
venv/bin/python -m multiagent.tune tune.agent=validator 'tune.compare=["9η μέτρηση: hint","validator.hint=False"]'
```

Άλλοι τρόποι αξιολόγησης του Validator (10η μέτρηση, `reports/multiagent.md`):

```bash
# ελεγχόμενες δοκιμές: η ίδια ερώτηση με αλλαγμένη λίστα υποψήφιων (multiagent/probes.py)
venv/bin/python -m multiagent.tune tune.agent=validator tune.probe=remove        # χωρίς τη σωστή: σωστό το «καμία»· το BERT όπως χωρίς αυτήν (από 2/12)
venv/bin/python -m multiagent.tune tune.agent=validator tune.probe=right_last validator.hint=false   # θέση
venv/bin/python -m multiagent.tune tune.agent=validator tune.probe=sibling       # μία «αδελφή» της σωστής στις υποψήφιες
venv/bin/python -m multiagent.tune tune.agent=validator tune.probe=top10         # 10 υποψήφιες αντί για 5
# παραλλαγές (typo, filler, χωρίς τόνους, greeklish), μαζί με τις αρχικές στην ίδια εκτέλεση
venv/bin/python scripts/make_validator_variants.py
venv/bin/python -m multiagent.tune tune.agent=validator \
    'tune.sets=[validator/claude_test,validator/claude_test2,validator/claude_variants_dev]'
# δύσκολες περιπτώσεις (42, με το χέρι: άρνηση, πολύ σύντομες, θολές, εντολή μέσα στην ερώτηση, εκτός Δήμου, …)
venv/bin/python -m multiagent.tune tune.agent=validator 'tune.sets=[validator/claude_hard_dev]'
# ο τελικός έλεγχος: σωστή και λάθος απάντηση για κάθε ερώτηση
venv/bin/python scripts/make_final_set.py
venv/bin/python -m multiagent.tune tune.agent=final
# σύγκριση δύο ρυθμίσεών του στο ίδιο σετ: McNemar, AUC, ανά είδος απάντησης, ανά 1.000, κανόνες (28η μέτρηση)
python3 -I scripts/compare_final.py final/m28_test "<config βάσης>" "<config υποψήφιας>"
# βάσεις σύγκρισης στο ίδιο σετ (multiagent/baselines.py)
venv/bin/python -m multiagent.tune tune.agent=validator validator=fixed validator.pick=bert   # το BERT μόνο του
venv/bin/python -m multiagent.tune tune.agent=validator validator=embed                      # bge-m3
```

Μετά από κάθε αλλαγή του Validator αξίζουν τρία, γιατί βρήκαν τα αδύναμα σημεία στη 10η μέτρηση:
- το `tune.probe=remove`: το ακριβό λάθος, μια λάθος υπηρεσία όταν λείπει η σωστή
- το `tune.compare` με την προηγούμενη ρύθμιση, στις ίδιες ερωτήσεις: ο θόρυβος του `tev1:4b` είναι ±2 στις 150
- οι δύσκολες περιπτώσεις

| Agent | Τι μετρά |
|---|---|
| `security` | σωστή ετικέτα· αιτήματα που κόπηκαν· χειραγώγηση που πέρασε· επείγοντα και «εκτός αρμοδιότητας» που αναγνωρίστηκαν |
| `validator` | σωστή επιλογή· λάθος επιλογή (σίγουρα λάθη)· «καμία» ενώ η σωστή ήταν στις υποψήφιες· πόσες φορές η σωστή ήταν στις υποψήφιες (το καλύτερο δυνατό)· ευθείες και «αβέβαιες» απαντήσεις, σωστές και λάθος, με `strict`, `trust_bert` και `trust_bert_min` πάνω στις ίδιες απαντήσεις, και πόσες αβέβαιες λάθος έχουν τη σωστή στις άλλες επιλογές, με τη σειρά του BERT και του Validator, και με ένα 3ο κουμπί, την επόμενη του BERT ή την πιο πιθανή «αδελφή» (στήλη `family_ok`, 11η μέτρηση)· στο αρχείο και τα `confidence`, `p_none`, `margin`. Από 30/11 (`multiagent/stats.py`): διάστημα 95% για τις σωστές· **βαθμονόμηση** (σε κάθε ζώνη πιθανότητας πόσες ήταν σωστές, ECE, Brier)· **κίνδυνος–κάλυψη** (AURC: πόσα λάθη μένουν αν δίνονται ευθείες πρώτα οι πιο σίγουρες)· **«καμία»** (precision, recall, και πόσο καλά το `p_none` ξεχωρίζει πότε λείπει η σωστή, AUC)· **κόστος ανά ερώτηση** με τα βάρη του `tune.costs` (πρόταση: σίγουρο λάθος 5, αβέβαιο λάθος 1, «καμία» με σωστή 1)· **τι προσθέτει πάνω στο BERT μόνο του** (διόρθωσε / χάλασε, McNemar· στήλη `bert_right`) |
| `split` | σωστός αριθμός αιτημάτων· χώρισε χωρίς λόγο· δεν χώρισε· άλλαξε τις λέξεις του πολίτη |
| `reform` | όπου το BERT είναι αβέβαιο: η αναδιατύπωση βοήθησε, οδήγησε σε λάθος, ή απορρίφθηκε |
| `final` | ο τελικός έλεγχος του Validator: «όχι» σε λάθος απάντηση (recall), «όχι» σε σωστή (ψευδής συναγερμός), precision του «όχι» |

Κάθε απάντηση γράφεται στο `reports/tune_<agent>.csv`, με στήλη `config` τις αλλαγές της
εκτέλεσης. Παραδείγματα σαρώσεων: `configs/sweep/security_models.yaml` (δύο μοντέλα) και
`configs/sweep/validator_texts.yaml` (περιγραφές × πρώτη επιλογή του BERT). Ό,τι διαλέξουμε
εδώ θέλει επιβεβαίωση σε νέο σετ και σε όλη τη ροή (`multiagent.measure`).

### Έλεγχοι χωρίς Ollama

```bash
venv/bin/python -m unittest discover -s tests -v
```

Ελέγχουν ότι κάθε ρύθμιση στήνεται και ότι κάθε δρόμος του pipeline κάνει αυτό που
περιμένουμε (χειραγώγηση, επείγον, «εκτός αρμοδιότητας», ερώτηση με κουμπιά, μοντέλο
που αποτυγχάνει ή απαντά κάτι που δεν διαβάζεται), με τα κομμάτια «δοσμένα». Τρέχουν σε λίγα δευτερόλεπτα. Δεν
μετρούν πόσο καλά απαντούν τα μοντέλα· αυτό το κάνουν τα σετ ερωτήσεων.

| Αρχείο | Τι ελέγχει |
|---|---|
| `tests/test_validator.py` | τον Validator (μόνο αυτόν: `venv/bin/python tests/test_validator.py -v`) |
| `tests/test_multiagent.py` | όλα τα άλλα: ρυθμίσεις, δρόμοι του pipeline, prompts, tune, στατιστικά, σετ της ομάδας |
| `tests/support.py` | δεν είναι έλεγχοι· τα κοινά βοηθητικά (`NO_OLLAMA`, `run`, «δοσμένα» μοντέλα `ScriptedModel`/`ScriptedLLM`) |

## Τι δεν έχει γίνει ακόμα

- Δεν έχει συνδεθεί με το παράθυρο ή το web demo.
- Η μνήμη υπηρεσίας του bot (ερωτήσεις συνέχειας όπως «τι χαρτιά θέλει;») δεν περνά από εδώ.
- Ο Planner του σχήματος Planner–Observer δεν υπάρχει: τη σειρά την ορίζει ο κώδικας (`Pipeline`).
