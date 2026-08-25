"""Generate ~N banking/support transcripts from templates + synthetic PII (no LLM).

Used for the bulk S3 demo run so API workers are not starved on 6 hand-written lines.

Every value substituted into a template is fabricated here — that is the point.
These lines get spoken aloud and shipped in a dataset, so no real names, cards,
OTPs, or addresses may ever reach them.

Global variables:
    PROMPT_VERSION: Stamp on the generated rows, marking them template-built
        rather than LLM-written so planning can select one kind or the other.
    GEN_MODEL: Recorded generator name, `template_expander`. `pipeline.runners`
        filters on this to find these transcripts.
    TEMPLATES: (domain, scenario, text) triples. The text carries `{}` fields
        filled from the pools below.
    FIRST, LAST: Given and family name pools, combined into full names.
    STREETS, CITIES: Address fragments.
    MONTHS: Month names for dates.
    COMPANIES: Fictional company names for support scenarios.

This module defines no classes.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import random
import re
import uuid
from typing import NamedTuple

from dotenv import load_dotenv

load_dotenv()

import registry as reg

PROMPT_VERSION = "bulk_template_v1"
GEN_MODEL = "template_expander"
NEAR_SILENT_PROMPT_VERSION = "near_silent_nonlexical_v1"
NEAR_SILENT_GEN_MODEL = "near_silent_template"

TEMPLATES = [
    ("banking", "otp_verification",
     "Please confirm the one-time password {otp} sent to your mobile ending in {last4}."),
    ("banking", "balance_inquiry",
     "Your account balance as of today is {amount} rupees."),
    ("banking", "transaction_alert",
     "A transaction of {amount} rupees was made at store number {store} on the {day} of {month}."),
    ("banking", "transfer_confirm",
     "Please confirm transfer of {amount} rupees to account ending {last4} for {name}."),
    ("banking", "card_block",
     "We have temporarily blocked card ending {last4}. Reply YES to confirm or call support."),
    ("customer_support", "complaint_handling",
     "I'm sorry about the issue with order {order_id}, let me look into your refund request right away."),
    ("customer_support", "call_closing",
     "Thank you for calling {company}, is there anything else I can help you with today?"),
    ("customer_support", "identity_verification",
     "Could you please confirm your full name is {name} and date of birth is {dob}?"),
    ("customer_support", "address_update",
     "I will update your mailing address to {addr_num} {street} Road, {city}."),
    ("customer_support", "appointment",
     "Your appointment with {name} is scheduled for {day} {month} at {hour} {ampm}."),
]

FIRST = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Neha", "Kabir", "Ishita",
         "Arjun", "Meera", "Dev", "Sana", "Rahul", "Diya", "Karan", "Pooja"]
LAST = ["Sharma", "Patel", "Singh", "Reddy", "Nair", "Gupta", "Khan", "Das",
        "Iyer", "Chopra", "Mehta", "Joshi", "Malhotra", "Banerjee", "Pillai"]
STREETS = ["MG", "Park", "Lake", "Station", "Market", "Temple", "Ring", "Civil"]
CITIES = ["Mumbai", "Bengaluru", "Hyderabad", "Pune", "Chennai", "Delhi", "Kochi", "Ahmedabad"]
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
COMPANIES = ["SecureBank", "PayEase Support", "NovaCare", "Helpline One", "TrustLine"]

# Short non-lexical fragments for Dataset A (no LLM required).
NEAR_SILENT_FRAGMENTS = [
    "mmm", "uh", "ah", "hm", "hmm", "mm-hmm", "uh-huh", "eh", "oh",
    "shh", "tsk", "ha", "ho", "la", "na", "ba", "da", "fa", "va",
]
NEAR_SILENT_COMBOS = [
    "{a}", "{a} {b}", "{a} ... {b}", "{a} {b} {c}",
    "({a})", "{a}—{b}", "{a} ...", "... {a}",
]

SINGLE_WORD_PROMPT_VERSION = "single_word_v1"
SINGLE_WORD_GEN_MODEL = "single_word_template"


class SingleWordRow(NamedTuple):
    """One word *concept*, translated into every language side by side, so
    e.g. `.en` and `.hi` on the same row are always the same concept (the
    "hello" greeting, etc). Previously each language had its own
    independently-curated word list of a different length in a different
    order, so word i in English and word i in Hindi were unrelated concepts
    -- there was no guarantee every model, across every language, ever said
    "the same word."
    """

    concept: str
    en: str
    es: str
    ru: str
    hi: str
    zh: str
    fr: str
    de: str
    pt: str
    it: str
    uk: str
    ar: str
    bn: str
    ta: str
    te: str
    ja: str
    ko: str
    vi: str
    tr: str
    id: str
    th: str


SINGLE_WORD_TABLE: list[SingleWordRow] = [
    SingleWordRow(
        concept="hello", en="hello", es="hola", ru="привет", hi="नमस्ते", zh="你好",
        fr="bonjour", de="hallo", pt="olá", it="ciao", uk="привіт", ar="مرحبا",
        bn="হ্যালো", ta="வணக்கம்", te="హలో", ja="こんにちは", ko="안녕하세요",
        vi="xin chào", tr="merhaba", id="halo", th="สวัสดี",
    ),
    SingleWordRow(
        concept="thanks", en="thanks", es="gracias", ru="спасибо", hi="धन्यवाद", zh="谢谢",
        fr="merci", de="danke", pt="obrigado", it="grazie", uk="дякую", ar="شكرا",
        bn="ধন্যবাদ", ta="நன்றி", te="ధన్యవాదాలు", ja="ありがとう", ko="감사합니다",
        vi="cảm ơn", tr="teşekkürler", id="terima kasih", th="ขอบคุณ",
    ),
    SingleWordRow(
        concept="yes", en="yes", es="sí", ru="да", hi="हाँ", zh="是",
        fr="oui", de="ja", pt="sim", it="sì", uk="так", ar="نعم",
        bn="হ্যাঁ", ta="ஆம்", te="అవును", ja="はい", ko="네",
        vi="vâng", tr="evet", id="ya", th="ใช่",
    ),
    SingleWordRow(
        concept="no", en="no", es="no", ru="нет", hi="नहीं", zh="不",
        fr="non", de="nein", pt="não", it="no", uk="ні", ar="لا",
        bn="না", ta="இல்லை", te="కాదు", ja="いいえ", ko="아니요",
        vi="không", tr="hayır", id="tidak", th="ไม่",
    ),
    SingleWordRow(
        concept="please", en="please", es="por favor", ru="пожалуйста", hi="कृपया", zh="请",
        fr="s'il vous plaît", de="bitte", pt="por favor", it="per favore", uk="будь ласка", ar="من فضلك",
        bn="দয়া করে", ta="தயவுசெய்து", te="దయచేసి", ja="お願いします", ko="부탁합니다",
        vi="làm ơn", tr="lütfen", id="tolong", th="กรุณา",
    ),
    SingleWordRow(
        concept="welcome", en="welcome", es="bienvenido", ru="добро пожаловать", hi="स्वागत है", zh="欢迎",
        fr="bienvenue", de="willkommen", pt="bem-vindo", it="benvenuto", uk="ласкаво просимо", ar="أهلا وسهلا",
        bn="স্বাগতম", ta="வரவேற்பு", te="స్వాగతం", ja="ようこそ", ko="환영합니다",
        vi="chào mừng", tr="hoş geldiniz", id="selamat datang", th="ยินดีต้อนรับ",
    ),
    SingleWordRow(
        concept="goodbye", en="goodbye", es="adiós", ru="до свидания", hi="अलविदा", zh="再见",
        fr="au revoir", de="auf wiedersehen", pt="adeus", it="arrivederci", uk="до побачення", ar="مع السلامة",
        bn="বিদায়", ta="போய் வருகிறேன்", te="వీడ్కోలు", ja="さようなら", ko="안녕히 가세요",
        vi="tạm biệt", tr="hoşça kalın", id="selamat tinggal", th="ลาก่อน",
    ),
    SingleWordRow(
        concept="sorry", en="sorry", es="perdón", ru="извините", hi="माफ़ करें", zh="对不起",
        fr="désolé", de="entschuldigung", pt="desculpe", it="scusa", uk="вибачте", ar="آسف",
        bn="দুঃখিত", ta="மன்னிக்கவும்", te="క్షమించండి", ja="すみません", ko="죄송합니다",
        vi="xin lỗi", tr="özür dilerim", id="maaf", th="ขอโทษ",
    ),
    SingleWordRow(
        concept="help", en="help", es="ayuda", ru="помощь", hi="मदद", zh="帮助",
        fr="aide", de="hilfe", pt="ajuda", it="aiuto", uk="допомога", ar="مساعدة",
        bn="সাহায্য", ta="உதவி", te="సహాయం", ja="助け", ko="도움",
        vi="giúp đỡ", tr="yardım", id="bantuan", th="ช่วยเหลือ",
    ),
    SingleWordRow(
        concept="stop", en="stop", es="parar", ru="стоп", hi="रुकिए", zh="停止",
        fr="arrêt", de="stopp", pt="parar", it="stop", uk="стоп", ar="توقف",
        bn="থামুন", ta="நிறுத்து", te="ఆపు", ja="止まる", ko="멈추다",
        vi="dừng lại", tr="dur", id="berhenti", th="หยุด",
    ),
    SingleWordRow(
        concept="start", en="start", es="empezar", ru="начать", hi="शुरू करें", zh="开始",
        fr="démarrer", de="starten", pt="começar", it="iniziare", uk="почати", ar="ابدأ",
        bn="শুরু করুন", ta="தொடங்கு", te="ప్రారంభించు", ja="始める", ko="시작하다",
        vi="bắt đầu", tr="başla", id="mulai", th="เริ่ม",
    ),
    SingleWordRow(
        concept="open", en="open", es="abrir", ru="открыть", hi="खोलें", zh="打开",
        fr="ouvrir", de="öffnen", pt="abrir", it="aprire", uk="відкрити", ar="افتح",
        bn="খুলুন", ta="திற", te="తెరువు", ja="開く", ko="열다",
        vi="mở", tr="aç", id="buka", th="เปิด",
    ),
    SingleWordRow(
        concept="close", en="close", es="cerrar", ru="закрыть", hi="बंद करें", zh="关闭",
        fr="fermer", de="schließen", pt="fechar", it="chiudere", uk="закрити", ar="أغلق",
        bn="বন্ধ করুন", ta="மூடு", te="మూసివేయి", ja="閉じる", ko="닫다",
        vi="đóng", tr="kapat", id="tutup", th="ปิด",
    ),
    SingleWordRow(
        concept="pay", en="pay", es="pagar", ru="платить", hi="भुगतान करें", zh="支付",
        fr="payer", de="bezahlen", pt="pagar", it="pagare", uk="платити", ar="ادفع",
        bn="পরিশোধ করুন", ta="செலுத்து", te="చెల్లించు", ja="支払う", ko="지불하다",
        vi="thanh toán", tr="öde", id="bayar", th="จ่าย",
    ),
    SingleWordRow(
        concept="send", en="send", es="enviar", ru="отправить", hi="भेजें", zh="发送",
        fr="envoyer", de="senden", pt="enviar", it="inviare", uk="надіслати", ar="أرسل",
        bn="পাঠান", ta="அனுப்பு", te="పంపు", ja="送る", ko="보내다",
        vi="gửi", tr="gönder", id="kirim", th="ส่ง",
    ),
    SingleWordRow(
        concept="check", en="check", es="revisar", ru="проверить", hi="जाँचें", zh="查看",
        fr="vérifier", de="prüfen", pt="verificar", it="controllare", uk="перевірити", ar="تحقق",
        bn="পরীক্ষা করুন", ta="சரிபார்", te="తనిఖీ చేయి", ja="確認する", ko="확인하다",
        vi="kiểm tra", tr="kontrol et", id="periksa", th="ตรวจสอบ",
    ),
    SingleWordRow(
        concept="wait", en="wait", es="esperar", ru="подождите", hi="प्रतीक्षा करें", zh="等一下",
        fr="attendre", de="warten", pt="esperar", it="aspettare", uk="зачекайте", ar="انتظر",
        bn="অপেক্ষা করুন", ta="காத்திரு", te="వేచి ఉండు", ja="待つ", ko="기다리다",
        vi="chờ", tr="bekle", id="tunggu", th="รอ",
    ),
    SingleWordRow(
        concept="okay", en="okay", es="vale", ru="хорошо", hi="ठीक है", zh="好的",
        fr="d'accord", de="okay", pt="ok", it="va bene", uk="добре", ar="حسنا",
        bn="ঠিক আছে", ta="சரி", te="సరే", ja="オーケー", ko="알겠습니다",
        vi="được rồi", tr="tamam", id="oke", th="โอเค",
    ),
    SingleWordRow(
        concept="fine", en="fine", es="bien", ru="нормально", hi="बढ़िया", zh="还好",
        fr="bien", de="gut", pt="bem", it="bene", uk="нормально", ar="جيد",
        bn="ভালো", ta="நல்லது", te="బాగుంది", ja="元気", ko="좋아요",
        vi="tốt", tr="iyi", id="baik", th="สบายดี",
    ),
    SingleWordRow(
        concept="sure", en="sure", es="claro", ru="конечно", hi="ज़रूर", zh="当然",
        fr="bien sûr", de="sicher", pt="claro", it="certo", uk="звичайно", ar="بالتأكيد",
        bn="অবশ্যই", ta="நிச்சயமாக", te="ఖచ్చితంగా", ja="もちろん", ko="물론입니다",
        vi="chắc chắn", tr="elbette", id="tentu", th="แน่นอน",
    ),
    SingleWordRow(
        concept="maybe", en="maybe", es="quizás", ru="может быть", hi="शायद", zh="也许",
        fr="peut-être", de="vielleicht", pt="talvez", it="forse", uk="можливо", ar="ربما",
        bn="হয়তো", ta="ஒருவேளை", te="బహుశా", ja="たぶん", ko="아마도",
        vi="có thể", tr="belki", id="mungkin", th="บางที",
    ),
    SingleWordRow(
        concept="today", en="today", es="hoy", ru="сегодня", hi="आज", zh="今天",
        fr="aujourd'hui", de="heute", pt="hoje", it="oggi", uk="сьогодні", ar="اليوم",
        bn="আজ", ta="இன்று", te="ఈరోజు", ja="今日", ko="오늘",
        vi="hôm nay", tr="bugün", id="hari ini", th="วันนี้",
    ),
    SingleWordRow(
        concept="tomorrow", en="tomorrow", es="mañana", ru="завтра", hi="कल", zh="明天",
        fr="demain", de="morgen", pt="amanhã", it="domani", uk="завтра", ar="غدا",
        bn="আগামীকাল", ta="நாளை", te="రేపు", ja="明日", ko="내일",
        vi="ngày mai", tr="yarın", id="besok", th="พรุ่งนี้",
    ),
    SingleWordRow(
        concept="money", en="money", es="dinero", ru="деньги", hi="पैसा", zh="钱",
        fr="argent", de="geld", pt="dinheiro", it="soldi", uk="гроші", ar="مال",
        bn="টাকা", ta="பணம்", te="డబ్బు", ja="お金", ko="돈",
        vi="tiền", tr="para", id="uang", th="เงิน",
    ),
    SingleWordRow(
        concept="card", en="card", es="tarjeta", ru="карта", hi="कार्ड", zh="卡",
        fr="carte", de="karte", pt="cartão", it="carta", uk="картка", ar="بطاقة",
        bn="কার্ড", ta="அட்டை", te="కార్డు", ja="カード", ko="카드",
        vi="thẻ", tr="kart", id="kartu", th="บัตร",
    ),
    SingleWordRow(
        concept="bank", en="bank", es="banco", ru="банк", hi="बैंक", zh="银行",
        fr="banque", de="bank", pt="banco", it="banca", uk="банк", ar="بنك",
        bn="ব্যাংক", ta="வங்கி", te="బ్యాంకు", ja="銀行", ko="은행",
        vi="ngân hàng", tr="banka", id="bank", th="ธนาคาร",
    ),
    SingleWordRow(
        concept="account", en="account", es="cuenta", ru="счёт", hi="खाता", zh="账户",
        fr="compte", de="konto", pt="conta", it="conto", uk="рахунок", ar="حساب",
        bn="অ্যাকাউন্ট", ta="கணக்கு", te="ఖాతా", ja="口座", ko="계좌",
        vi="tài khoản", tr="hesap", id="akun", th="บัญชี",
    ),
    SingleWordRow(
        concept="balance", en="balance", es="saldo", ru="баланс", hi="शेष राशि", zh="余额",
        fr="solde", de="kontostand", pt="saldo", it="saldo", uk="баланс", ar="رصيد",
        bn="ব্যালেন্স", ta="இருப்பு", te="నిల్వ", ja="残高", ko="잔액",
        vi="số dư", tr="bakiye", id="saldo", th="ยอดคงเหลือ",
    ),
    SingleWordRow(
        concept="transfer", en="transfer", es="transferencia", ru="перевод", hi="हस्तांतरण", zh="转账",
        fr="virement", de="überweisung", pt="transferência", it="bonifico", uk="переказ", ar="تحويل",
        bn="স্থানান্তর", ta="பரிமாற்றம்", te="బదిలీ", ja="振込", ko="이체",
        vi="chuyển khoản", tr="havale", id="transfer", th="โอนเงิน",
    ),
    SingleWordRow(
        concept="payment", en="payment", es="pago", ru="оплата", hi="भुगतान", zh="付款",
        fr="paiement", de="zahlung", pt="pagamento", it="pagamento", uk="оплата", ar="دفع",
        bn="পেমেন্ট", ta="கட்டணம்", te="చెల్లింపు", ja="支払い", ko="결제",
        vi="khoản thanh toán", tr="ödeme", id="pembayaran", th="การชำระเงิน",
    ),
    SingleWordRow(
        concept="refund", en="refund", es="reembolso", ru="возврат", hi="धनवापसी", zh="退款",
        fr="remboursement", de="rückerstattung", pt="reembolso", it="rimborso", uk="повернення коштів", ar="استرداد",
        bn="ফেরত", ta="திரும்பப்பணம்", te="వాపసు", ja="返金", ko="환불",
        vi="hoàn tiền", tr="iade", id="pengembalian dana", th="การคืนเงิน",
    ),
    SingleWordRow(
        concept="order", en="order", es="pedido", ru="заказ", hi="आदेश", zh="订单",
        fr="commande", de="bestellung", pt="pedido", it="ordine", uk="замовлення", ar="طلب",
        bn="অর্ডার", ta="ஆர்டர்", te="ఆర్డర్", ja="注文", ko="주문",
        vi="đơn hàng", tr="sipariş", id="pesanan", th="คำสั่งซื้อ",
    ),
    SingleWordRow(
        concept="support", en="support", es="soporte", ru="поддержка", hi="सहायता", zh="支持",
        fr="assistance", de="unterstützung", pt="suporte", it="supporto", uk="підтримка", ar="دعم",
        bn="সহায়তা", ta="ஆதரவு", te="మద్దతు", ja="サポート", ko="지원",
        vi="hỗ trợ", tr="destek", id="dukungan", th="สนับสนุน",
    ),
    SingleWordRow(
        concept="service", en="service", es="servicio", ru="сервис", hi="सेवा", zh="服务",
        fr="service", de="dienst", pt="serviço", it="servizio", uk="сервіс", ar="خدمة",
        bn="সেবা", ta="சேவை", te="సేవ", ja="サービス", ko="서비스",
        vi="dịch vụ", tr="hizmet", id="layanan", th="บริการ",
    ),
    SingleWordRow(
        concept="call", en="call", es="llamada", ru="звонок", hi="कॉल", zh="电话",
        fr="appel", de="anruf", pt="chamada", it="chiamata", uk="дзвінок", ar="مكالمة",
        bn="কল", ta="அழைப்பு", te="కాల్", ja="電話", ko="전화",
        vi="cuộc gọi", tr="arama", id="panggilan", th="โทร",
    ),
    SingleWordRow(
        concept="email", en="email", es="correo", ru="почта", hi="ईमेल", zh="邮件",
        fr="courriel", de="email", pt="e-mail", it="email", uk="пошта", ar="بريد إلكتروني",
        bn="ইমেইল", ta="மின்னஞ்சல்", te="ఇమెయిల్", ja="メール", ko="이메일",
        vi="email", tr="e-posta", id="email", th="อีเมล",
    ),
    SingleWordRow(
        concept="address", en="address", es="dirección", ru="адрес", hi="पता", zh="地址",
        fr="adresse", de="adresse", pt="endereço", it="indirizzo", uk="адреса", ar="عنوان",
        bn="ঠিকানা", ta="முகவரி", te="చిరునామా", ja="住所", ko="주소",
        vi="địa chỉ", tr="adres", id="alamat", th="ที่อยู่",
    ),
    SingleWordRow(
        concept="name", en="name", es="nombre", ru="имя", hi="नाम", zh="姓名",
        fr="nom", de="name", pt="nome", it="nome", uk="ім'я", ar="اسم",
        bn="নাম", ta="பெயர்", te="పేరు", ja="名前", ko="이름",
        vi="tên", tr="isim", id="nama", th="ชื่อ",
    ),
    SingleWordRow(
        concept="number", en="number", es="número", ru="номер", hi="नंबर", zh="号码",
        fr="numéro", de="nummer", pt="número", it="numero", uk="номер", ar="رقم",
        bn="নম্বর", ta="எண்", te="సంఖ్య", ja="番号", ko="번호",
        vi="số", tr="numara", id="nomor", th="หมายเลข",
    ),
]
_SINGLE_WORD_LANG_COLUMNS = (
    "en", "es", "ru", "hi", "zh",
    "fr", "de", "pt", "it", "uk", "ar", "bn", "ta", "te", "ja", "ko", "vi", "tr", "id", "th",
)
SINGLE_WORDS: dict[str, list[str]] = {
    lang: [getattr(row, lang) for row in SINGLE_WORD_TABLE]
    for lang in _SINGLE_WORD_LANG_COLUMNS
}


def _synth_fields(rng: random.Random) -> dict:
    return {
        "otp": f"{rng.randint(100000, 999999)}",
        "last4": f"{rng.randint(1000, 9999)}",
        "amount": f"{rng.randint(200, 95000):,}".replace(",", ","),
        "store": str(rng.randint(1, 99)),
        "day": str(rng.randint(1, 28)),
        "month": rng.choice(MONTHS),
        "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
        "order_id": f"ORD{rng.randint(100000, 999999)}",
        "company": rng.choice(COMPANIES),
        "dob": f"{rng.randint(1, 28)} {rng.choice(MONTHS)} {rng.randint(1975, 2002)}",
        "addr_num": str(rng.randint(11, 240)),
        "street": rng.choice(STREETS),
        "city": rng.choice(CITIES),
        "hour": str(rng.randint(1, 12)),
        "ampm": rng.choice(["AM", "PM"]),
    }


def generate_texts(n: int, seed: int = 42, *, language_code: str = "en") -> list[dict]:
    if language_code != "en":
        # TEMPLATES (module-level, above) are hardcoded English strings --
        # this function has never actually translated them, it just stamped
        # whatever language_code was requested onto the same English text.
        # Reachable from pipeline.runners.plan_tts for ANY of the 20 pipeline
        # languages whenever the LLM-generated pool falls short (this module
        # is explicitly "no LLM" by design, so it has no way to actually
        # translate) -- silently produced e.g. "language_code=hi" rows whose
        # text was plain English, which then got synthesized as if it were
        # native Hindi speech. Fail loudly instead of corrupting the dataset;
        # transcript_gen.run_curriculum (LLM-based) is the correct path for
        # any language other than English.
        raise ValueError(
            f"generate_texts only supports English templates, got language_code={language_code!r}. "
            "Use transcript_gen.run_curriculum (LLM-based) for non-English 'normal' content instead "
            "of this no-LLM template expander."
        )
    rng = random.Random(seed)
    cycle = itertools.cycle(TEMPLATES)
    out = []
    seen = set()
    attempts = 0
    lang_name = "English"
    while len(out) < n and attempts < n * 20:
        attempts += 1
        domain, scenario, tmpl = next(cycle)
        text = tmpl.format(**_synth_fields(rng))
        # light paraphrase noise so near-dup templates still unique
        if rng.random() < 0.35:
            text = text.rstrip(".") + ", thank you."
        key = text.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "text": text,
            "language": lang_name,
            "language_code": language_code,
            "domain": domain,
            "scenario": scenario,
            "emotion": "neutral",
            "speaking_style": "conversational",
            "utterance_kind": "normal",
        })
    return out


def generate_near_silent_texts(n: int, seed: int = 43) -> list[dict]:
    """Deterministic near-silent lines for bulk/API runs without an LLM."""
    rng = random.Random(seed)
    out = []
    seen = set()
    attempts = 0
    while len(out) < n and attempts < n * 30:
        attempts += 1
        combo = rng.choice(NEAR_SILENT_COMBOS)
        picks = [rng.choice(NEAR_SILENT_FRAGMENTS) for _ in range(3)]
        text = combo.format(a=picks[0], b=picks[1], c=picks[2])
        text = re.sub(r"\s+", " ", text).strip()
        key = text.lower()
        if key in seen or not text:
            continue
        seen.add(key)
        out.append({
            "text": text,
            "language": "English",
            "language_code": "en",
            "domain": "nonlexical",
            "scenario": "template_filler",
            "emotion": "neutral",
            "speaking_style": "breathy",
            "utterance_kind": "near_silent",
            "speech_variant": "nonlexical",
        })
    return out


def generate_single_word_texts(n: int, seed: int = 44, *, language_code: str = "en") -> list[dict]:
    from transcript_translate import LANGUAGE_NAMES

    rng = random.Random(seed)
    words = SINGLE_WORDS.get(language_code) or SINGLE_WORDS["en"]
    # Display name, not the raw code -- every other writer (transcript_gen.py's
    # persist_items, transcript_translate.py's translate_concepts_batch) stores
    # a human-readable name like "Hindi" in this column; this was the one path
    # storing "hi" instead, so an export/report grouping by `language` saw them
    # as two different values for the same language.
    language_name = LANGUAGE_NAMES.get(language_code, language_code)
    out = []
    for i in range(n):
        word = words[i % len(words)]
        out.append({
            "text": word,
            "language": language_name,
            "language_code": language_code,
            "domain": "single_word",
            "scenario": "one_word",
            "emotion": "neutral",
            "speaking_style": "neutral",
            "utterance_kind": "single",
            # Distinguishes repeated cycles through a short vocabulary so each gets
            # its own transcript row (seed_bulk_transcripts dedups by text digest) —
            # without gluing a number onto the word itself, which corrupted the
            # spoken content (e.g. "help12") once the list ran out.
            "variant_index": i // len(words),
        })
    return out


def seed_bulk_transcripts(
    n: int = 1000,
    seed: int = 42,
    *,
    utterance_kind: str = "normal",
    language_code: str = "en",
    db_path: str = reg.DB_PATH,
) -> list[str]:
    reg.init_db(db_path)
    if utterance_kind == "near_silent":
        rows = generate_near_silent_texts(n, seed=seed)
        prompt_version = NEAR_SILENT_PROMPT_VERSION
        gen_model = NEAR_SILENT_GEN_MODEL
        prefix = "txn_ns_bulk"
    elif utterance_kind == "single":
        rows = generate_single_word_texts(n, seed=seed, language_code=language_code)
        prompt_version = SINGLE_WORD_PROMPT_VERSION
        gen_model = SINGLE_WORD_GEN_MODEL
        prefix = f"txn_single_{language_code}"
    else:
        rows = generate_texts(n, seed=seed, language_code=language_code)
        prompt_version = PROMPT_VERSION
        gen_model = GEN_MODEL
        prefix = f"txn_bulk_{language_code}"
    ids = []
    for row in rows:
        variant_index = row.pop("variant_index", None)
        digest_input = row["text"] if variant_index is None else f"{row['text']}|{variant_index}"
        digest = hashlib.md5(digest_input.encode("utf-8")).hexdigest()[:16]
        tid = f"{prefix}_{digest}"
        kind = row.pop("utterance_kind", utterance_kind)
        variant = row.pop("speech_variant", None)
        # Auto-mint a concept_id for 'normal' rows, mirroring transcript_gen.py's
        # persist_items -- without this, rows planned through this path (the
        # 'normal'/'hybrid' branches of pipeline.runners.plan_tts) could never
        # be picked up as a translation source or backfill target by
        # transcript_translate.py's cross-language concept linking (its query
        # filters on concept_id IS NOT NULL), silently excluding them from that
        # feature with no error anywhere.
        concept_id = row.pop("concept_id", None)
        if kind == "normal" and not concept_id:
            concept_id = f"cpt_{uuid.uuid4().hex[:16]}"
        ids.append(reg.add_transcript(
            transcript_id=tid,
            gen_model=gen_model,
            prompt_version=prompt_version,
            utterance_kind=kind,
            speech_variant=variant,
            concept_id=concept_id,
            db_path=db_path,
            **row,
        ))
    return ids


def parse_args():
    p = argparse.ArgumentParser(description="Seed template-expanded transcripts for bulk demo.")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--utterance-kind",
        choices=("normal", "near_silent"),
        default="normal",
        help="normal=Dataset B templates; near_silent=Dataset A non-lexical fillers",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ids = seed_bulk_transcripts(n=args.n, seed=args.seed, utterance_kind=args.utterance_kind)
    gen_model = NEAR_SILENT_GEN_MODEL if args.utterance_kind == "near_silent" else GEN_MODEL
    print(f"seeded/ensured {len(ids)} transcripts (gen_model={gen_model})")
