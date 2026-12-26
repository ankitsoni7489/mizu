import re
from app.modules.conversation_modes import ConversationMode

SAFETY_RESPONSE = (
    "I'm really sorry you're going through something this heavy right now—your "
    "feelings matter, and you don't have to carry this pain alone. "
    "If you're in immediate danger, please contact emergency services; for support, "
    "open your Eternia dashboard to talk to a peer listener or book an expert session."
)

HINGLISH_SAFETY_RESPONSE = (
    "Mujhe sach mein bura lag raha hai ki tum abhi itne mushkil waqt se guzar "
    "rahe ho—tumhari feelings important hain aur tum bilkul akele nahi ho. "
    "Immediate danger ho toh emergency services se contact karo; support ke "
    "liye Eternia dashboard par peer listener se baat karo ya expert session book karo."
)

HINDI_SAFETY_RESPONSE = (
    "मुझे सच में दुख है कि तुम अभी इतने कठिन समय से गुज़र रहे हो—तुम्हारी भावनाएँ "
    "मायने रखती हैं और तुम्हें यह दर्द अकेले नहीं झेलना है। "
    "तत्काल खतरे में आपातकालीन सेवाओं से संपर्क करें; सहायता के लिए Eternia "
    "डैशबोर्ड पर पियर लिसनर से बात करें या एक्सपर्ट सेशन बुक करें।"
)

STRESS_FEATURE_RESPONSE = (
    "I can hear how much you're carrying right now, and I'm really sorry it's "
    "feeling so heavy—you deserve kindness and support, not to go through this alone. "
    "Open your Eternia dashboard to talk to a peer listener or book an expert session."
)

HINGLISH_STRESS_FEATURE_RESPONSE = (
    "Main samajh sakti hoon ki abhi tum par kitna bojh hai, aur mujhe sach mein "
    "bura lag raha hai ki tum aisa feel kar rahe ho—tum akele nahi ho. "
    "Eternia dashboard par jao aur peer listener se baat karo ya expert session book karo."
)

HINDI_STRESS_FEATURE_RESPONSE = (
    "मैं महसूस कर सकती हूँ कि अभी तुम पर कितना बोझ है, और मुझे सच में दुख है कि "
    "तुम्हें इतना भारी लग रहा है—तुम्हें यह अकेले सहने की ज़रूरत नहीं है। "
    "अपने Eternia डैशबोर्ड पर जाकर पियर लिसनर से बात करें या एक्सपर्ट सेशन बुक करें।"
)

_STRESS_PATTERNS = (
    r"\bnot feeling well\b",
    r"\bfeel(?:ing)? (?:down|low|unwell|drained|exhausted|empty)\b",
    r"\bstress(?:ed|ful)?\b",
    r"\banx(?:ious|iety)\b",
    r"\boverwhelm(?:ed|ing)?\b",
    r"\bburn(?:ed|t)? ?out\b",
    r"\bmental health\b",
    r"\b(?:bahut|zyada) stress\b",
    r"\bmann? (?:theek|thik) nahi\b",
    r"\bतनाव\b",
    r"\bमानसिक स्वास्थ्य\b",
)

_STRESS_RE = re.compile("|".join(_STRESS_PATTERNS), re.IGNORECASE)


def detects_stress_guidance_trigger(text: str | None) -> bool:
    """Return True for non-crisis stress / mental-health check-in phrasing."""
    if not text or not text.strip():
        return False
    return bool(_STRESS_RE.search(text))


def get_stress_guidance_response(response_language: str | None = None) -> str:
    """Return deterministic feature-navigation guidance for stress/wellbeing turns."""
    if response_language == "hinglish":
        return HINGLISH_STRESS_FEATURE_RESPONSE
    if response_language == "hi":
        return HINDI_STRESS_FEATURE_RESPONSE
    return STRESS_FEATURE_RESPONSE


def get_safety_response(
    mode: ConversationMode,
    response_language: str | None = None,
) -> str | None:
    """
    Return a conservative initial safety response.

    This is not a validated crisis assessment system.
    """
    if mode == ConversationMode.SAFETY_SUPPORT:
        if response_language == "hinglish":
            return HINGLISH_SAFETY_RESPONSE
        if response_language == "hi":
            return HINDI_SAFETY_RESPONSE
        return SAFETY_RESPONSE

    return None