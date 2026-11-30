"""Self-contained 100% public-domain 9-language / 6-script Markdown demo library for coregrad-Byte."""

from __future__ import annotations

import json
from pathlib import Path

MULTILINGUAL_DEMO_ARTICLES: tuple[tuple[str, str, str], ...] = (
    (
        "01_en_voyager.md",
        "Voyager 1 Space Probe",
        (
            "# Voyager 1 Space Probe\n\n"
            "Voyager 1 is a space probe launched by NASA on September 5, 1977, to study the outer Solar System "
            "and interstellar space. It passed Jupiter in March 1979 and Saturn in November 1980, revealing "
            "active volcanism on Io and a dense nitrogen atmosphere on Titan.\n\n"
            "On August 25, 2012, Voyager 1 crossed the heliopause at approximately 121 astronomical units (AU) "
            "from the Sun, becoming the first human-made spacecraft to enter interstellar space. Its Golden Record "
            "carries spoken greetings in 55 languages and 90 minutes of music.\n"
        ),
    ),
    (
        "02_de_mont_blanc.md",
        "Mont Blanc und die Alpen",
        (
            "# Mont Blanc und die Alpen\n\n"
            "Der Mont Blanc ist mit einer offiziellen Höhe von 4808 Metern der höchste Berg der Alpen und der "
            "Europäischen Union. Er liegt im Mont-Blanc-Massiv an der Grenze zwischen Frankreich und Italien.\n\n"
            "Die Erstbesteigung gelang am 8. August 1786 durch Jacques Balmat und Michel-Gabriel Paccard aus Chamonix. "
            "Der Mont-Blanc-Tunnel verbindet seit 1965 Chamonix in Frankreich mit Courmayeur im italienischen Aostatal "
            "und besitzt eine Gesamtlänge von 11,6 Kilometern.\n"
        ),
    ),
    (
        "03_fr_marie_curie.md",
        "Marie Curie et la radioactivité",
        (
            "# Marie Curie et la radioactivité\n\n"
            "Marie Skłodowska-Curie (1867–1934) est une physicienne et chimiste polonaise naturalisée française. "
            "En 1898, avec Pierre Curie, elle découvre deux nouveaux éléments chimiques : le polonium et le radium.\n\n"
            "Elle reçoit le prix Nobel de physique en 1903 (partagé avec Pierre Curie et Henri Becquerel) puis le "
            "prix Nobel de chimie en 1911 pour l'isolement du radium pur. Elle reste la première personne à avoir "
            "remporté deux prix Nobel dans deux disciplines scientifiques distinctes.\n"
        ),
    ),
    (
        "04_la_bibliotheca_alexandrina.md",
        "Bibliotheca Alexandrina",
        (
            "# Bibliotheca Alexandrina\n\n"
            "Bibliotheca Alexandrina in Aegypto sub regibus Ptolemaeis saeculo tertio ante Christum natum condita est. "
            "Eratosthenes Cyrenaeus, qui circa annum 245 a.C.n. bibliothecarius factus est, circumferentiam terrae "
            "geometria et umbris solis ad 252000 stadia computavit.\n\n"
            "In Musaeo Alexandrino viri docti librorum papyraceorum centena milia collegerunt atque catalogum "
            "Pinakes a Callimacho compositum servaverunt.\n"
        ),
    ),
    (
        "05_grc_archimedes.md",
        "Ἀρχιμήδης ὁ Συρακούσιος",
        (
            "# Ἀρχιμήδης ὁ Συρακούσιος\n\n"
            "Ἀρχιμήδης ὁ Συρακούσιος (περὶ 287–212 π.Χ.) ἦν μαθηματικός, φυσικός, μηχανικὸς καὶ ἀστρονόμος Ἕλλην. "
            "Ἐν τῷ βιβλίῳ «Κύκλου μέτρησις» ἀπέδειξεν ὅτι ὁ λόγος π κεῖται μεταξὺ 3 + 10/71 καὶ 3 + 1/7.\n\n"
            "Πρὸς δὲ τούτοις εὗρε τὴν ἀρχὴν τῆς ὑδροστατικῆς περὶ τῶν ἐπιπλεόντων σωμάτων καὶ τὸν κοχλίαν "
            "τὸν ἀντλοῦντα ὕδωρ ἐν Αἰγύπτῳ.\n"
        ),
    ),
    (
        "06_ar_alkhwarizmi.md",
        "محمد بن موسى الخوارزمي",
        (
            "# محمد بن موسى الخوارزمي\n\n"
            "محمد بن موسى الخوارزمي (حوالي 780–850 ميلادي) عالم رياضيات وفلك وجغرافيا عمل في بيت الحكمة في بغداد "
            "خلال العصر العباسي. ألّف نحو عام 820 ميلادي كتاب «المختصر في حساب الجبر والمقابلة» الذي أسس علم الجبر "
            "بصفته علماً مستقلاً.\n\n"
            "كما ساهمت ترجمات كتبه إلى اللاتينية في نشر الأرقام الهندية العربية في أوروبا، ومن اسمه اشتُقّ مصطلح "
            "«الخوارزمية» (Algorithm) المستخدم في علوم الحاسوب.\n"
        ),
    ),
    (
        "07_sa_aryabhata.md",
        "आर्यभटः तथा आर्यभटीयम्",
        (
            "# आर्यभटः तथा आर्यभटीयम्\n\n"
            "आर्यभटः (जन्म ४७६ ईसवीये वर्षे) भारतस्य महान् गणितज्ञः ज्योतिर्विदः च आसीत्। सः कुसुमपुरे "
            "(पाटलिपुत्रे) स्थित्वा ४९९ तमे वर्षे «आर्यभटीयम्» इति प्रसिद्धं ग्रन्थं रचितवान्।\n\n"
            "अस्मिन् ग्रन्थे १२१ श्लोकाः सन्ति। आर्यभटेन पाई (π) इत्यस्य सन्निकटं मानं ३.१४१६ इति निर्दिष्टं, "
            "तथा पृथिव्याः स्व-अक्षे भ्रमणस्य सिद्धान्तः अपि प्रतिपादितः।\n"
        ),
    ),
    (
        "08_bo_lhasa_potala.md",
        "ལྷ་ས་དང་པོ་ཏ་ལ།",
        (
            "# ལྷ་ས་དང་པོ་ཏ་ལ།\n\n"
            "ལྷ་ས་ནི་བོད་ཀྱི་རྒྱལ་ས་རྙིང་པ་ཡིན་ཞིང་མཚོ་ངོས་ལས་མཐོ་ཚད་སྨི་ 3656 ཡོད། "
            "དུས་རབས་བདུན་པར་ཆོས་རྒྱལ་སྲོང་བཙན་སྒམ་པོས་ར་ས་འཕྲུལ་སྣང་གཙུག་ལག་ཁང་དང་དམར་པོ་རིའི་སྟེང་ཕོ་བྲང་ཐོག་མར་བཞེངས།\n\n"
            "ཕོ་བྲང་པོ་ཏ་ལ་ནི་དུས་རབས་བཅུ་བདུན་པར་རྒྱལ་དབང་ལྔ་པ་ཆེན་པོས་རྒྱ་བསྐྱེད་མཛད་ཅིང་། "
            "སྤྱི་ལོ་ 1994 ལོར་འཛམ་གླིང་ཤུལ་བཞག་རིག་གནས་ཀྱི་མིང་ཐོར་བཀོད།\n"
        ),
    ),
    (
        "09_zh_changjiang.md",
        "长江与中国水系",
        (
            "# 长江与中国水系\n\n"
            "长江全长约6300公里，是中国最长、亚洲第一长河，世界第三长河。它发源于青藏高原唐古拉山脉主峰各拉丹冬雪山，"
            "流经11个省级行政区，最终在上海崇明岛附近注入东海。\n\n"
            "长江流域面积约180万平方公里，著名支流包括雅砻江、岷江、嘉陵江和汉江。位于湖北省宜昌市的三峡大坝于2006年主体工程完工。\n"
        ),
    ),
)

MULTILINGUAL_DEMO_QUESTIONS: tuple[dict[str, str], ...] = (
    {"lang": "en", "question": "In what year did Voyager 1 cross the heliopause, and at how many AU?", "expected": "2012, 121 AU"},
    {"lang": "de", "question": "Wie hoch ist der Mont Blanc und wie lang ist der Mont-Blanc-Tunnel?", "expected": "4808 Meter, 11,6 km"},
    {"lang": "fr", "question": "En quelles années Marie Curie a-t-elle reçu ses deux prix Nobel ?", "expected": "1903 et 1911"},
    {"lang": "la", "question": "Quot stadia Eratosthenes pro circumferentia terrae computavit?", "expected": "252000 stadia"},
    {"lang": "grc", "question": "Τί ἀπέδειξεν Ἀρχιμήδης περὶ τοῦ λόγου π;", "expected": "3 + 10/71 .. 3 + 1/7"},
    {"lang": "ar", "question": "في أي عام تقريباً ألّف الخوارزمي كتاب الجبر والمقابلة؟", "expected": "820"},
    {"lang": "sa", "question": "आर्यभटीयम् ग्रन्थे कति श्लोकाः सन्ति?", "expected": "121"},
    {"lang": "bo", "question": "ལྷ་སའི་མཚོ་ངོས་ལས་མཐོ་ཚད་སྨི་ག་ཚོད་ཡོད།", "expected": "3656"},
    {"lang": "zh", "question": "长江全长约多少公里，发源于哪里？", "expected": "6300公里 / 唐古拉山脉"},
)


def build_multilingual_demo_library(out_dir: Path) -> Path:
    """Write the self-contained 9-language public-domain Markdown demo library to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, _title, body in MULTILINGUAL_DEMO_ARTICLES:
        (out_dir / fname).write_text(body, encoding="utf-8")
    (out_dir / "_demo_questions.json").write_text(
        json.dumps(list(MULTILINGUAL_DEMO_QUESTIONS), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_dir
