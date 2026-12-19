"""A synthetic enterprise knowledge base with known answers.

Six domains, fictional entities, one passage per (entity, attribute). Half the
questions reuse the passage's wording; half paraphrase it ("how long does it
stay in the body?" for half-life), which is where purely lexical matching
struggles and a model that reads meaning should not.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

DOMAINS = {
    "oncology drug": {
        "names": ["Velrastatin", "Oncarin", "Tepzimab", "Lumafenib", "Corvaplatin", "Zentuxan", "Brivolimab", "Natrexib"],
        "attrs": {
            "indication": ("{e} is indicated for {v}.", ["metastatic melanoma", "HER2+ breast cancer", "small-cell lung cancer",
                                                         "multiple myeloma", "pancreatic adenocarcinoma"],
                           ["What is {e} indicated for?", "Which patients is {e} approved to treat?"]),
            "dosing": ("The recommended dose of {e} is {v}.", ["200 mg every 3 weeks", "5 mg/kg weekly", "40 mg once daily",
                                                              "10 mg twice daily", "1,200 mg every 4 weeks"],
                       ["What is the recommended dose of {e}?", "How much {e} should a patient be given?"]),
            "half_life": ("{e} has an elimination half-life of {v}.", ["14 hours", "6 days", "21 days", "36 hours", "9 hours"],
                          ["What is the half-life of {e}?", "How long does {e} stay in the body?"]),
            "adverse_event": ("The most common adverse event with {e} is {v}.", ["fatigue", "neutropenia", "rash", "diarrhea", "nausea"],
                              ["What is the most common adverse event with {e}?", "What side effect do patients on {e} report most?"]),
        },
    },
    "supplier": {
        "names": ["Northwind Polymers", "Kestrel Metals", "Aurora Glassworks", "Halden Chemicals", "Pinecrest Textiles",
                  "Solano Circuits", "Ridgeway Packaging", "Marlow Resins"],
        "attrs": {
            "lead_time": ("The standard lead time for {e} is {v}.", ["3 weeks", "45 days", "10 business days", "12 weeks", "6 weeks"],
                          ["What is the lead time for {e}?", "How long do orders from {e} take to arrive?"]),
            "location": ("{e} manufactures from its plant in {v}.", ["Monterrey, Mexico", "Gdansk, Poland", "Penang, Malaysia",
                                                                    "Pune, India", "Ohio, USA"],
                         ["Where is {e}'s plant located?", "Which country does {e} ship from?"]),
            "risk": ("{e} currently carries a supply risk rating of {v}.", ["low", "medium", "high", "critical", "watchlist"],
                     ["What is the supply risk rating of {e}?", "How risky is it to depend on {e}?"]),
            "material": ("{e} is the primary source of {v}.", ["polypropylene pellets", "cold-rolled steel", "borosilicate vials",
                                                               "solvent blends", "PCB assemblies"],
                         ["What is {e} the primary source of?", "What do we mainly buy from {e}?"]),
        },
    },
    "forecasting model": {
        "names": ["Helios-Weekly", "Tidewater-ETS", "Granite-GBM", "Sable-Prophet", "Juniper-Hier", "Orca-DeepAR",
                  "Quill-Croston", "Vesper-LLM"],
        "attrs": {
            "horizon": ("{e} produces forecasts over a horizon of {v}.", ["13 weeks", "6 months", "18 months", "4 weeks", "2 years"],
                        ["What is the forecast horizon of {e}?", "How far ahead does {e} predict?"]),
            "accuracy": ("In the last backtest {e} achieved a WAPE of {v}.", ["8.2%", "11.5%", "14.9%", "6.7%", "19.3%"],
                         ["What WAPE did {e} achieve in backtest?", "How accurate is {e}?"]),
            "owner": ("{e} is owned and maintained by the {v} team.", ["demand planning", "commercial analytics", "supply chain data science",
                                                                       "finance FP&A", "market access"],
                      ["Which team owns {e}?", "Who should I contact about {e}?"]),
            "refresh": ("{e} is retrained {v}.", ["every Monday", "monthly", "quarterly", "nightly", "after each promo cycle"],
                        ["How often is {e} retrained?", "When does {e} get updated with new data?"]),
        },
    },
    "airline policy": {
        "names": ["SkyFlex Fare", "Basic Saver", "Premium Plus", "Corporate Pass", "Family Bundle", "Red-Eye Special",
                  "Student Fare", "Senior Fare"],
        "attrs": {
            "baggage": ("The {e} includes {v}.", ["one 23 kg checked bag", "cabin bag only", "two 32 kg checked bags",
                                                  "one 15 kg checked bag", "no free baggage"],
                        ["What baggage allowance comes with the {e}?", "Can I bring a suitcase on the {e}?"]),
            "change_fee": ("Changing a {e} ticket costs {v}.", ["nothing", "$75", "$150", "$40 plus fare difference", "50% of the fare"],
                           ["What is the change fee for the {e}?", "How much does it cost to move my {e} flight?"]),
            "refund": ("The {e} is {v}.", ["fully refundable", "non-refundable", "refundable as travel credit",
                                           "refundable within 24 hours only", "refundable minus a $100 fee"],
                       ["Is the {e} refundable?", "Can I get my money back on a {e} ticket?"]),
            "lounge": ("Lounge access on the {e} is {v}.", ["included", "not available", "available for $35",
                                                           "included on long-haul only", "available with status"],
                       ["Does the {e} include lounge access?", "Can I use the airport lounge with a {e} ticket?"]),
        },
    },
}


@dataclass
class Passage:
    id: int
    text: str
    entity: str
    attr: str
    domain: str


@dataclass
class Query:
    text: str
    gold: int          # passage id
    paraphrased: bool


def make_corpus(seed: int = 0) -> tuple[list[Passage], list[Query]]:
    rng = random.Random(seed)
    passages: list[Passage] = []
    queries: list[Query] = []
    for domain, spec in DOMAINS.items():
        for e in spec["names"]:
            for attr, (tmpl, values, questions) in spec["attrs"].items():
                v = rng.choice(values)
                pid = len(passages)
                text = f"{e} ({domain}). " + tmpl.format(e=e, v=v)
                passages.append(Passage(pid, text, e, attr, domain))
                queries.append(Query(questions[0].format(e=e), pid, False))
                queries.append(Query(questions[1].format(e=e), pid, True))
    return passages, queries
