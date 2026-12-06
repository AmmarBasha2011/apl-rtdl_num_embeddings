"""مولّد تلقائياً — مكتبة rtdl_num_embeddings لـ APL.

مكتبة rtdl_num_embeddings للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية rtdl_num_embeddings، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

RTDL_NUM_EMBEDDINGS_FUNCS = {
    "رتدل_نوم_يمبيدينجس_بيريوديك_يمبيدينجس": "rtdl_num_embeddings.PeriodicEmbeddings",
    "رتدل_نوم_يمبيدينجس_بيريوديك_يمبيدينجس_جلب_اوتبوت_شاب": "rtdl_num_embeddings.PeriodicEmbeddings.get_output_shape",
    "رتدل_نوم_يمبيدينجس_بيريوديك_يمبيدينجس_فوروارد": "rtdl_num_embeddings.PeriodicEmbeddings.forward",
    "رتدل_نوم_يمبيدينجس_بيسيويس_لينير_يمبيدينجس": "rtdl_num_embeddings.PiecewiseLinearEmbeddings",
    "رتدل_نوم_يمبيدينجس_بيسيويس_لينير_يمبيدينجس_جلب_اوتبوت_شاب": "rtdl_num_embeddings.PiecewiseLinearEmbeddings.get_output_shape",
    "رتدل_نوم_يمبيدينجس_بيسيويس_لينير_يمبيدينجس_فوروارد": "rtdl_num_embeddings.PiecewiseLinearEmbeddings.forward",
    "رتدل_نوم_يمبيدينجس_بيسيويس_لينير_ينكودينج": "rtdl_num_embeddings.PiecewiseLinearEncoding",
    "رتدل_نوم_يمبيدينجس_بيسيويس_لينير_ينكودينج_جلب_اوتبوت_شاب": "rtdl_num_embeddings.PiecewiseLinearEncoding.get_output_shape",
    "رتدل_نوم_يمبيدينجس_بيسيويس_لينير_ينكودينج_فوروارد": "rtdl_num_embeddings.PiecewiseLinearEncoding.forward",
    "رتدل_نوم_يمبيدينجس_كومبوت_بينس": "rtdl_num_embeddings.compute_bins",
    "رتدل_نوم_يمبيدينجس_لينير_ري_LU_يمبيدينجس": "rtdl_num_embeddings.LinearReLUEmbeddings",
    "رتدل_نوم_يمبيدينجس_لينير_ري_LU_يمبيدينجس_جلب_اوتبوت_شاب": "rtdl_num_embeddings.LinearReLUEmbeddings.get_output_shape",
    "رتدل_نوم_يمبيدينجس_لينير_ري_LU_يمبيدينجس_فوروارد": "rtdl_num_embeddings.LinearReLUEmbeddings.forward",
    "رتدل_نوم_يمبيدينجس_لينير_يمبيدينجس": "rtdl_num_embeddings.LinearEmbeddings",
    "رتدل_نوم_يمبيدينجس_لينير_يمبيدينجس_جلب_اوتبوت_شاب": "rtdl_num_embeddings.LinearEmbeddings.get_output_shape",
    "رتدل_نوم_يمبيدينجس_لينير_يمبيدينجس_ريسيت_باراميتيرس": "rtdl_num_embeddings.LinearEmbeddings.reset_parameters",
    "رتدل_نوم_يمبيدينجس_لينير_يمبيدينجس_فوروارد": "rtdl_num_embeddings.LinearEmbeddings.forward",
}

RTDL_NUM_EMBEDDINGS_CONSTS = {
}

IMPORT_MODULES = ['rtdl_num_embeddings']
IMPORT_CHECK = r"(?<![\w.])(?:rtdl_num_embeddings)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

RTDL_NUM_EMBEDDINGS_HELP = [
    "# rtdl_num_embeddings - مكتبة rtdl_num_embeddings للغة APL",
]

_RTDL_NUM_EMBEDDINGS_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _rtdl_num_embeddings_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in RTDL_NUM_EMBEDDINGS_CONSTS:
        return RTDL_NUM_EMBEDDINGS_CONSTS[word]
    if word in RTDL_NUM_EMBEDDINGS_FUNCS:
        return RTDL_NUM_EMBEDDINGS_FUNCS[word] + (open_paren or "")
    return match.group(0)


def RTDL_NUM_EMBEDDINGS_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _RTDL_NUM_EMBEDDINGS_TOKEN.sub(_rtdl_num_embeddings_replace, text)
