"""Is an article really about the stock it is tagged with?

A hand check of random events found that about 28% of the headlines the models read did not mention the
company at all (a TotalEnergies deal tagged CVX, a Valentine's games list tagged MSFT), and about 5% were
automatic filler ("Here's how much you would have made owning KLA stock"). Boudoukh et al. (2019) find
that days with only such unidentified news move like days with no news, so they dilute the signal.

Per (ticker, article):
  relevant   names the company (or its ticker) in the headline, or tags only this stock;
             and is neither filler nor a round-up
  filler     evergreen or machine-made pieces with no new information
  roundup    lists about many stocks ("top 5 downgrades", "stocks to watch")
  reactive   describes a price move that already happened ("shares are trading higher after ...")
  weight     1 for an article about this stock alone, 0.5 when it tags 2-5 stocks
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Names and well-known products that identify each company in a headline (lower case, whole words).
NAMES = {
    "AAL": ["american airlines"], "AAPL": ["apple", "iphone"], "ABT": ["abbott"], "ACN": ["accenture"],
    "ADBE": ["adobe"], "ADI": ["analog devices"], "ADP": ["automatic data", "adp"], "ALB": ["albemarle"],
    "AMAT": ["applied materials"], "AMD": ["amd", "advanced micro"], "AMGN": ["amgen"], "AMT": ["american tower"],
    "AMZN": ["amazon", "aws"], "ASML": ["asml"], "AVGO": ["broadcom"], "AXP": ["american express", "amex"],
    "AZO": ["autozone"], "BA": ["boeing"], "BAC": ["bank of america", "bofa"], "BIDU": ["baidu"],
    "BKNG": ["booking holdings", "booking.com", "priceline"], "BSX": ["boston scientific"], "BX": ["blackstone"],
    "C": ["citigroup", "citi"], "CAT": ["caterpillar"], "CDNS": ["cadence"], "CHTR": ["charter communications", "spectrum"],
    "CI": ["cigna"], "CMCSA": ["comcast", "nbcuniversal"], "CMG": ["chipotle"], "COP": ["conocophillips"],
    "COST": ["costco"], "CRM": ["salesforce"], "CSX": ["csx"], "CVX": ["chevron"], "DAL": ["delta air", "delta"],
    "DE": ["deere"], "DHR": ["danaher"], "DIS": ["disney", "espn"], "DVN": ["devon"], "DXCM": ["dexcom"],
    "EL": ["estee lauder", "estée lauder"], "EOG": ["eog"], "FDX": ["fedex"], "FSLR": ["first solar"],
    "GE": ["general electric", "ge aerospace", "ge vernova", "ge healthcare"], "GILD": ["gilead"],
    "GOOG": ["alphabet", "google", "youtube", "waymo"], "GS": ["goldman"], "HD": ["home depot"], "HUM": ["humana"],
    "INTC": ["intel"], "JNJ": ["johnson & johnson", "johnson &amp; johnson", "j&j", "jnj"], "JPM": ["jpmorgan", "jp morgan", "chase"],
    "KLAC": ["kla"], "KO": ["coca-cola", "coca cola", "coke"], "LLY": ["eli lilly", "lilly"], "LMT": ["lockheed"],
    "LOW": ["lowe's", "lowes", "lowe’s"], "META": ["meta", "facebook", "instagram", "whatsapp", "zuckerberg"],
    "MRK": ["merck", "keytruda"], "MRVL": ["marvell"], "MS": ["morgan stanley"], "MSFT": ["microsoft", "azure", "xbox"],
    "MU": ["micron"], "NEE": ["nextera"], "NEM": ["newmont"], "NFLX": ["netflix"], "NKE": ["nike"],
    "NOC": ["northrop"], "NVDA": ["nvidia", "jensen huang"], "ORCL": ["oracle"], "ORLY": ["o'reilly", "o’reilly"],
    "OXY": ["occidental"], "PEP": ["pepsico", "pepsi"], "PFE": ["pfizer"], "PGR": ["progressive"], "PLD": ["prologis"],
    "PNC": ["pnc"], "QCOM": ["qualcomm"], "REGN": ["regeneron"], "SYK": ["stryker"], "T": ["at&t", "at&amp;t"],
    "TGT": ["target corp", "target's", "target’s", "target stores", "target stock", "target shares"], "TJX": ["tjx", "tj maxx", "marshalls"],
    "TMO": ["thermo fisher"], "TMUS": ["t-mobile"], "TSLA": ["tesla", "elon musk"], "TSM": ["tsmc", "taiwan semiconductor"],
    "TXN": ["texas instruments"], "UNH": ["unitedhealth", "optum"], "UNP": ["union pacific"], "UPS": ["ups", "united parcel"],
    "USB": ["u.s. bancorp", "us bancorp", "u.s. bank"], "V": ["visa"], "VLO": ["valero"], "VRTX": ["vertex"],
    "WFC": ["wells fargo"], "WMT": ["walmart"], "XOM": ["exxon"],
}
FORMER = {"META": ["FB"], "BKNG": ["PCLN"]}

FILLER = re.compile(
    r"here's how much|would have made|invested in .{0,40}(?:years? ago|would be worth)|performance versus peers|"
    r"insights into .{0,40}(?:performance|peers)|p/e ratio|price over earnings|short interest|unusual options|"
    r"options activity|option alert|whale|technical analysis|key trading signal|a look at .{0,30}(?:valuation|ratio)|"
    r"earnings preview|what to expect|analyst ratings? for|how is the market feeling|what does the options market|"
    r"\bmarket clubhouse\b|\bbenzinga pro\b|stocks? that|smart money|rsi indicator|options trends|"
    r"competitor analysis|and competitors in|debt overview|behind the scenes of|final trades|"
    r"\b(?:is|are) (?:it|they) (?:a )?(?:buy|sell)\b|should you buy|top picks", re.I)
ROUNDUP = re.compile(
    r"top \d+ (?:up|down)grades|top (?:up|down)grades|here are (?:the )?top|stocks? (?:moving|to watch|making|that|which)|"
    r"\bmovers\b|gainers|losers|52-week|mid-?(?:day|morning|afternoon) (?:market|update)|market (?:update|wrap|in \d)|"
    r"price target changes|earnings scheduled|week ahead|before the bell|bulls and bears|picks and pans|"
    r"most-searched|this week in|\b\d+ stocks?\b|and \d+ other stocks|s&p 500 (?:settles|closes|opens|futures)|"
    r"dow (?:jumps|falls|futures)|nasdaq (?:jumps|falls|futures)|stock futures", re.I)
REACTIVE = re.compile(
    r"shares (?:are |were )?(?:trading|moving|up|down|rise|fall|jump|drop|spike|surge|plunge|slide|gain|tumbl|sink|soar)|"
    r"why .{0,40}(?:stock|shares)|what's going on|stock (?:is|are) (?:trading|moving|rising|falling|soaring|sliding|sinking)|"
    r"(?:stock|shares) (?:spikes?|surges?|plunges?|sinks?|jumps?|tumbles?|soars?) (?:higher|lower|after|on|amid)", re.I)


def _name_pattern(ticker: str) -> re.Pattern:
    words = [re.escape(w) for w in NAMES.get(ticker, [])]
    tickers = [ticker, *FORMER.get(ticker, [])]
    ticker_part = "|".join(rf"\b{t}\b" for t in tickers if len(t) > 1)     # one-letter tickers (C, T, V) match too much
    name_part = "|".join(rf"(?<![a-z]){w}(?![a-z])" for w in words)
    return re.compile("|".join(p for p in [name_part] if p), re.I), (re.compile(ticker_part) if ticker_part else None)


def classify(news: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Relevance columns for one ticker's news file (same index)."""
    head = news["headline"].fillna("").astype(str)
    names, tick = _name_pattern(ticker)
    mentions = head.str.contains(names) if names.pattern else pd.Series(False, index=news.index)
    if tick is not None:
        mentions |= head.str.contains(tick)
    n_symbols = news["symbols"].map(len)
    filler = head.str.contains(FILLER)
    roundup = head.str.contains(ROUNDUP) | (n_symbols > 5)
    reactive = head.str.contains(REACTIVE)
    relevant = (mentions | (n_symbols == 1)) & ~filler & ~roundup
    return pd.DataFrame({"mentions": mentions, "filler": filler, "roundup": roundup, "reactive": reactive,
                         "relevant": relevant, "weight": np.where(n_symbols <= 1, 1.0, 0.5)}, index=news.index)
