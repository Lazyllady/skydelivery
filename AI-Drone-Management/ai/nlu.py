"""Intent classifier for the built-in agent (TF-IDF + logistic regression trained on example phrases)."""
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

EXAMPLES = {
    "briefing": ["daily briefing", "give me an overview of everything", "what is the situation", "summary of the fleet",
                 "analytics", "show statistics", "how are we doing today", "morning report", "fleet report"],
    "dispatch": ["dispatch all pending missions", "assign all waiting missions", "send out every pending mission",
                 "optimize dispatch", "auto assign all missions", "assign drones to everything", "optimal assignment"],
    "complete": ["complete all flights", "finish all flights", "fast forward all flights", "land everything",
                 "run flights to the end", "let all drones finish"],
    "charge": ["charge DR-003", "put drone 3 on the charger", "recharge the drone", "fully charge it", "plug in DR-002",
               "battery refill for drone 4"],
    "maintenance_set": ["maintenance DR-005", "ground drone 5 for service", "send DR-002 to repair",
                        "put the drone in maintenance", "service DR-001", "take drone 3 out of maintenance"],
    "register": ["register a new drone", "add a drone to the fleet", "register drone Falcon S2 at Dukem",
                 "new drone with 90 km range", "add new drone"],
    "cancel": ["cancel mission 2", "abort the mission", "cancel that mission", "stop mission 3", "delete this mission"],
    "whatif": ["can we deliver 4 kg from Sebeta to Adama", "is it possible to fly from Bole to Dukem",
               "what if we send 2 kg from Addis to Bishoftu", "how long would Sebeta to Adama take",
               "estimate the flight from Dukem to Sendafa", "is this route feasible", "could we carry 3 kg to Adama"],
    "create": ["create mission from Addis Ababa to Bishoftu", "new delivery from Sebeta to Adama 3 kg",
               "deliver 2 kg from Bole to Dukem", "send a drone from Dukem to Sendafa", "schedule a patrol from Adama to Bishoftu",
               "create urgent mission from Bole to Adama and assign", "add a critical delivery"],
    "recommend": ["recommend a drone for mission 1", "which drone is best for this mission", "rank the drones",
                  "compare drones for mission 2", "who should fly this mission", "show drone scores"],
    "assign_specific": ["assign DR-004 to mission 1", "use drone 3 for mission 2", "give mission 1 to DR-002",
                        "send DR-005 on mission 3"],
    "assign": ["assign mission 1", "assign it", "assign the best drone", "pick a drone for it", "go ahead and assign",
               "assign the latest mission"],
    "fly": ["fly", "advance the flights", "move the drones forward", "next step", "simulate flight progress",
            "run one step of the simulation", "continue the flights"],
    "battery": ["battery alerts", "which drones have low battery", "check batteries", "any drones low on power",
                "battery levels", "who needs charging"],
    "details": ["details DR-001", "tell me about drone 2", "show drone DR-003 info", "status of DR-004",
                "how is drone 5 doing"],
    "missions": ["show missions", "list pending missions", "show completed missions", "what missions do we have",
                 "mission list", "which missions are in progress"],
    "fleet": ["fleet status", "show all drones", "list the drones", "which drones are available", "drone overview",
              "how many drones do we have"],
    "weather_set": ["set wind to 30 km/h", "wind is 40 and raining", "it is raining now", "make the weather calm",
                    "change wind speed to 20", "clear skies no rain", "storm with strong wind"],
    "weather_status": ["what is the weather", "weather status", "is it safe to fly", "are we grounded", "check wind",
                       "can drones fly in this weather"],
    "route": ["plan a route from Sebeta to Adama", "show the path avoiding no fly zones", "route from Addis to Sendafa",
              "does the flight path avoid restricted zones", "plan the flight path between Bole and Dukem"],
    "autopilot": ["run autopilot", "autopilot for 3 rounds", "let the controller run", "run the ai controller",
                  "start autonomous mode", "tick the controller", "run 5 control cycles"],
    "log": ["show controller log", "what happened recently", "recent events", "show the event log", "controller history",
            "any alerts recently"],
    "risk": ["maintenance risk", "which drones need maintenance soon", "predict drone failures", "health of the fleet",
             "failure risk report", "which drone is most likely to break"],
    "explain": ["why was DR-004 chosen", "explain the assignment for mission 1", "why did you pick that drone",
                "justify the decision", "explain mission 2 decision", "why that drone"],
    "help": ["help", "what can you do", "hello", "hi", "hey there", "commands"],
}


@lru_cache(maxsize=1)
def _model():
    X, y = [], []
    for intent, ex in EXAMPLES.items():
        X += ex
        y += [intent] * len(ex)
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True),
                         LogisticRegression(C=20, max_iter=2000)).fit(X, y)


def classify(text):
    """-> (best intent, confidence, [(intent, prob) top 3])"""
    m = _model()
    p = m.predict_proba([text])[0]
    order = p.argsort()[::-1][:3]
    top = [(m.classes_[i], float(p[i])) for i in order]
    return top[0][0], top[0][1], top


CUSTOMER_EXAMPLES = {
    "order": ["I want to send a package from Bole to Adama", "deliver 2 kg of medicine to Sebeta", "I need to deliver food",
              "send documents to Dukem", "can you deliver something for me", "new delivery", "I want to send something",
              "ከቦሌ ወደ አዳማ ፓኬጅ መላክ እፈልጋለሁ", "መድሃኒት ማድረስ እፈልጋለሁ", "እቃ ልላክ", "አዲስ ትዕዛዝ",
              "ወደ ሰበታ ምግብ ላክልኝ", "ሰነድ ወደ ዱከም ማድረስ", "ከመርካቶ ወደ ቦሌ እሽግ ላክ", "ማድረስ እፈልጋለሁ",
              "eshig melak efeligalehu", "medhanit madres efeligalehu", "bole wede adama melak"],
    "track": ["where is my order", "track my delivery", "how long until it arrives", "status of my package",
              "is my drone coming", "where is my drone", "when will it arrive", "order status",
              "ትዕዛዜ የት ደረሰ", "እቃዬ የት ነው", "የማድረስ ሁኔታ", "መቼ ይደርሳል", "ድሮኑ የት ነው", "ትዕዛዜ የት ነው", "tizazie yet new"],
    "cancel": ["cancel my order", "I don't want it anymore", "stop the delivery", "please cancel the delivery",
               "cancel order", "ትዕዛዜን ሰርዝ", "መላኩን አቁም", "ትዕዛዙን ሰርዝልኝ", "ትዕዛዝ መሰረዝ እፈልጋለሁ"],
    "price": ["how much does it cost", "what is the price", "quote for delivery", "delivery fee", "how much to send 2 kg",
              "ዋጋው ስንት ነው", "የማድረስ ዋጋ", "ምን ያህል ያስከፍላል", "ዋጋ ንገረኝ", "ክፍያው ስንት ነው", "sint new"],
    "yes": ["yes", "confirm", "ok go ahead", "yes please", "sure", "do it", "place the order", "yes confirm",
            "አዎ", "እሺ", "አረጋግጣለሁ", "ይሁን", "እሺ ላክ", "አዎ አረጋግጥ", "አዎ ይሁን", "awo", "eshi"],
    "no": ["no", "never mind", "not now", "change it", "no thanks", "don't send it", "አይ", "አይደለም", "ተወው",
           "አይሆንም", "አልፈልግም", "አይ ተወው"],
    "my_orders": ["show my orders", "order history", "my deliveries", "list my orders", "previous orders",
                  "ትዕዛዞቼን አሳየኝ", "የቀድሞ ትዕዛዞች", "ታሪክ", "ትዕዛዞቼ"],
    "help": ["help", "what can you do", "commands", "how can you help me", "ምን ማድረግ ትችላለህ", "እርዳታ", "እርዳኝ", "irdata"],
    "greet": ["hello", "hi", "hey", "good morning", "good evening", "good afternoon", "selam", "ሰላም", "ሄሎ", "ሰላም ነው",
              "እንደምን አደሩ", "እንደምን ዋሉ", "እንደምን አመሹ", "ታዲያስ", "ሃይ", "endemin aderu", "tadiyas"],
    "how_are_you": ["how are you", "how are you doing", "how is it going", "what's up", "እንዴት ነህ", "እንዴት ነዎት",
                    "እንዴት ነው", "ደህና ነህ", "endet neh", "dehna neh", "endemin neh"],
    "identity": ["who are you", "what are you", "are you a robot", "are you a bot", "are you human", "what is your name",
                 "ማን ነህ", "ማን ነሽ", "ማነህ", "ስምህ ማን ነው", "ሰው ነህ ወይስ ሮቦት", "man neh"],
    "bye": ["bye", "goodbye", "see you", "see you later", "good night", "ቻው", "ደህና ሁኑ", "ደህና ሁን", "ደህና እደር", "ቻው ቻው", "dehna hunu"],
    "hours": ["what are your working hours", "are you open at night", "can I order at night", "do you work 24 hours",
              "when are you open", "ሌሊት ማዘዝ እችላለሁ", "ማታ ማዘዝ ይቻላል", "ሌሊት ይሰራል", "የስራ ሰዓት", "ስንት ሰዓት ይሰራል", "yesira seat"],
    "safety": ["is it safe", "is my package safe", "what if the drone crashes", "do drones avoid no fly zones",
               "is it secure", "ደህንነቱ የተጠበቀ ነው", "እቃዬ ደህና ነው", "ድሮኑ ቢወድቅስ", "ደህንነት"],
    "howitworks": ["how does it work", "how do I place an order", "how can I make an order", "how to order a delivery",
                   "explain the process", "what are the steps", "ማዘዝ እንዴት ነው", "እንዴት ነው የሚሰራው", "እንዴት ነው የማዘዘው",
                   "ሂደቱ ምንድን ነው", "endet yiseral"],
    "limits": ["how heavy can the package be", "maximum weight", "what is the weight limit", "how many kg can you carry",
               "can you carry 10 kg", "ከፍተኛ ክብደት", "ስንት ኪሎ ትሸከማላችሁ", "ክብደት ገደብ"],
    "speed": ["how fast is delivery", "how long does delivery take", "delivery time", "how fast are the drones",
              "ማድረስ ስንት ጊዜ ይወስዳል", "ድሮኑ ምን ያህል ፈጣን ነው", "ስንት ደቂቃ ይፈጃል"],
    "pay_help": ["how can I pay", "what payment methods do you accept", "do you accept telebirr", "can I pay with cbe birr",
                 "can I pay cash", "payment options", "በምን መክፈል እችላለሁ", "ቴሌብር ትቀበላላችሁ", "በጥሬ ገንዘብ መክፈል እችላለሁ",
                 "የክፍያ አማራጮች", "endet meflat"],
    "pay_now": ["I want to pay", "pay now", "show me the QR code", "let me pay for my order", "how do I pay for this order",
                "show payment code", "ልክፈል", "አሁን እከፍላለሁ", "QR ኮድ አሳየኝ", "ክፍያ ፈጽም", "kifiya"],
    "pay_status": ["did my payment go through", "have you received my payment", "is my order paid", "payment status",
                   "ክፍያዬ ደርሷል", "ክፍያዬ ደረሰ", "ከፍያለሁ ደርሷል", "ክፍያ ተረጋግጧል"],
    "receipt": ["send me the receipt", "I need a receipt", "give me my invoice", "payment receipt", "ደረሰኝ ስጠኝ", "ደረሰኝ እፈልጋለሁ",
                "ደረሰኝ"],
    "code": ["what is my delivery code", "tell me my code", "I forgot the code", "delivery pin", "ኮዴን ንገረኝ", "የማስረከቢያ ኮድ",
             "ኮድ ረሳሁ", "ኮዴ ምንድን ነው"],
    "support": ["I have a complaint", "talk to a human", "speak to an agent", "my package is late", "I have a problem",
                "this is not working", "customer service", "I want to talk to someone", "can someone call me", "I need help from a person", "ቅሬታ አለኝ", "ችግር አለ", "ሰው ማነጋገር እፈልጋለሁ", "እቃዬ ዘገየ", "ድጋፍ ያስፈልገኛል"],
    "reorder": ["send the same again", "repeat my last order", "order the same thing again", "same as last time",
                "reorder", "ድጋሚ ላክ", "እንደ ቀድሞው ላክ", "ያለፈውን ትዕዛዝ ድገም", "ያንኑ ድገም"],
    "phrasebook": ["teach me amharic", "amharic phrases", "how do I say hello in amharic", "learn some amharic",
                   "translate to amharic", "useful phrases", "አማርኛ አስተምረኝ", "የአማርኛ ሐረጎች", "ሐረጎች አስተምረኝ"],
    "coverage": ["where do you deliver", "which areas do you cover", "list of places", "do you deliver to adama",
                 "what cities do you serve", "ወደ የት ታደርሳላችሁ", "የትኞቹን አካባቢዎች ትሸፍናላችሁ", "የት የት ታደርሳላችሁ", "አካባቢዎች"],
    "weather": ["what is the weather", "is it windy", "can drones fly today", "is it raining", "weather now",
                "what if it rains", "what happens when it is windy", "የአየር ሁኔታ", "ዝናብ ቢዘንብስ", "ነፋስ ቢኖርስ", "ዛሬ ይበራል", "yeayer huneta"],
    "thanks": ["thanks", "thank you", "thanks a lot", "great thanks", "አመሰግናለሁ", "እናመሰግናለን", "አመሰግናለው", "በጣም አመሰግናለሁ",
               "ameseginalehu", "betam ameseginalehu"],
}


@lru_cache(maxsize=1)
def _cmodel():
    X, y = [], []
    for intent, ex in CUSTOMER_EXAMPLES.items():
        X += ex
        y += [intent] * len(ex)
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
                         LogisticRegression(C=30, max_iter=3000)).fit(X, y)


def classify_customer(text):
    m = _cmodel()
    p = m.predict_proba([text.lower()])[0]
    order = p.argsort()[::-1][:3]
    top = [(m.classes_[i], float(p[i])) for i in order]
    return top[0][0], top[0][1], top
