"""Built-in seed dataset (offline fallback + tests).

Provides everything the drift battery, the agent, training, evaluation and the
demo need to run with **NO torch and NO network**:

* ``SEED_REFERENCE`` — labelled topic news in the AG-News taxonomy
  (0=World, 1=Sports, 2=Business, 3=Sci/Tech), sober/formal headline style. This is
  the reference distribution + the training data for the offline TF-IDF classifier.
* ``SEED_OOD`` — stylistically very different text (casual social-media posts: slang,
  emoji, ALL-CAPS, short, misspelled). Used as a **real covariate/semantic drift**
  current window so the embedding + feature detectors fire offline.

The texts are original/synthetic (no copied dataset) and avoid real named
individuals. On Colab the real datasets (``fancyzhx/ag_news`` + a domain-shift
corpus) replace these; the injectors in :mod:`driftwatch.data.drift_inject` build
the labelled drift windows used for detector evaluation.
"""

from __future__ import annotations

from typing import Dict, List

# label: 0 = World, 1 = Sports, 2 = Business, 3 = Sci/Tech
SEED_REFERENCE: List[Dict] = [
    # ---- World (0) ----
    {"id": "w01", "label": 0, "text": "Diplomats from several nations met to negotiate a ceasefire along the disputed border region."},
    {"id": "w02", "label": 0, "text": "The national assembly passed a budget bill after a lengthy debate over public spending priorities."},
    {"id": "w03", "label": 0, "text": "Aid agencies delivered food and medical supplies to communities affected by the recent flooding."},
    {"id": "w04", "label": 0, "text": "Leaders of the regional bloc signed a trade agreement aimed at reducing tariffs between member states."},
    {"id": "w05", "label": 0, "text": "Election officials confirmed a high turnout as voters cast ballots in the general election."},
    {"id": "w06", "label": 0, "text": "The foreign ministry summoned an ambassador to discuss a dispute over fishing rights."},
    {"id": "w07", "label": 0, "text": "A summit on climate policy concluded with a joint statement on emissions targets."},
    {"id": "w08", "label": 0, "text": "Peacekeeping forces were deployed to monitor a fragile truce in the conflict zone."},
    {"id": "w09", "label": 0, "text": "The government announced new immigration procedures at major points of entry."},
    {"id": "w10", "label": 0, "text": "Protesters gathered in the capital to demand reforms to the electoral system."},
    {"id": "w11", "label": 0, "text": "International observers reported on the humanitarian situation in the besieged city."},
    {"id": "w12", "label": 0, "text": "Two neighbouring countries agreed to reopen a shared land crossing after months of closure."},
    # ---- Sports (1) ----
    {"id": "s01", "label": 1, "text": "The home side secured a narrow victory with a late goal in the second half of the match."},
    {"id": "s02", "label": 1, "text": "The defending champion advanced to the semifinals after a straight-sets win on centre court."},
    {"id": "s03", "label": 1, "text": "The national team named its squad ahead of the upcoming international tournament."},
    {"id": "s04", "label": 1, "text": "A record crowd watched the rivals draw in a tense derby at the city stadium."},
    {"id": "s05", "label": 1, "text": "The veteran striker scored a hat-trick to lift his club to the top of the league table."},
    {"id": "s06", "label": 1, "text": "The cyclist held off a late challenge to win the mountain stage of the race."},
    {"id": "s07", "label": 1, "text": "The franchise traded its star guard ahead of the league's transfer deadline."},
    {"id": "s08", "label": 1, "text": "Officials reviewed a disputed penalty using video replay before awarding the goal."},
    {"id": "s09", "label": 1, "text": "The swimmer set a national record in the final of the freestyle event."},
    {"id": "s10", "label": 1, "text": "The coach praised the team's defence after a clean sheet in the cup final."},
    {"id": "s11", "label": 1, "text": "The rookie quarterback threw two touchdowns in his debut start for the team."},
    {"id": "s12", "label": 1, "text": "The marathon runner finished strongly to claim her first major title."},
    # ---- Business (2) ----
    {"id": "b01", "label": 2, "text": "The company reported quarterly revenue above analyst expectations, lifting its share price."},
    {"id": "b02", "label": 2, "text": "The central bank kept its benchmark interest rate unchanged amid stable inflation data."},
    {"id": "b03", "label": 2, "text": "A major retailer announced plans to expand its operations into new markets next year."},
    {"id": "b04", "label": 2, "text": "Oil prices rose after producers agreed to extend output cuts through the next quarter."},
    {"id": "b05", "label": 2, "text": "The merger between the two firms received approval from competition regulators."},
    {"id": "b06", "label": 2, "text": "Unemployment figures fell slightly, pointing to steady growth in the labour market."},
    {"id": "b07", "label": 2, "text": "The airline posted a profit as travel demand recovered over the holiday season."},
    {"id": "b08", "label": 2, "text": "Investors reacted cautiously to the manufacturer's revised earnings guidance."},
    {"id": "b09", "label": 2, "text": "The startup raised a new funding round to scale its logistics platform."},
    {"id": "b10", "label": 2, "text": "Bond yields climbed as markets priced in expectations of tighter monetary policy."},
    {"id": "b11", "label": 2, "text": "The carmaker recalled a batch of vehicles to address a manufacturing defect."},
    {"id": "b12", "label": 2, "text": "Quarterly housing data showed a modest increase in new home construction."},
    # ---- Sci/Tech (3) ----
    {"id": "t01", "label": 3, "text": "Researchers published a method that improves the energy efficiency of large language models."},
    {"id": "t02", "label": 3, "text": "The space agency confirmed that its probe entered orbit around the distant planet."},
    {"id": "t03", "label": 3, "text": "A software company released a security update to patch a newly discovered vulnerability."},
    {"id": "t04", "label": 3, "text": "Scientists sequenced the genome of a microbe found in a deep-sea hydrothermal vent."},
    {"id": "t05", "label": 3, "text": "Engineers demonstrated a prototype battery that charges faster and lasts longer."},
    {"id": "t06", "label": 3, "text": "The chipmaker unveiled a processor designed to accelerate machine-learning workloads."},
    {"id": "t07", "label": 3, "text": "Astronomers detected a faint signal from a galaxy in the early universe using a new telescope."},
    {"id": "t08", "label": 3, "text": "A research team trained a model that predicts protein structures with high accuracy."},
    {"id": "t09", "label": 3, "text": "The platform rolled out end-to-end encryption for messages across its applications."},
    {"id": "t10", "label": 3, "text": "Developers open-sourced a toolkit for monitoring machine-learning models in production."},
    {"id": "t11", "label": 3, "text": "A study reported progress in using machine learning to forecast extreme weather events."},
    {"id": "t12", "label": 3, "text": "The lab demonstrated a quantum processor performing a benchmark calculation."},
]

# Stylistically very different text (casual social-media) — a covariate/semantic
# drift current window. Topics overlap with the reference but the surface form is
# short, slangy, emoji-laden, ALL-CAPS, and misspelled.
SEED_OOD: List[Dict] = [
    {"id": "o01", "text": "omg that goal was INSANE last nite ⚽🔥🔥 cant believe we won lmaooo"},
    {"id": "o02", "text": "ngl the new phone update is trash 🙄 battery dies in like 2 hrs smh"},
    {"id": "o03", "text": "stocks goin crazy rn 📈📈 bought the dip lets gooo 🚀💰"},
    {"id": "o04", "text": "WHO ELSE pulled an all nighter for the match?? worth it tbh 😭"},
    {"id": "o05", "text": "this new ai thing is kinda scary but also super cool?? idk 🤖"},
    {"id": "o06", "text": "traffic downtown is a NIGHTMARE today protest everywhere ugh 🚗"},
    {"id": "o07", "text": "ref needs glasses fr that was NOT a penalty 🤬 robbed us"},
    {"id": "o08", "text": "ceo said what now lol layoffs but record profits make it make sense 💀"},
    {"id": "o09", "text": "spacex launch was so pretty 🌌✨ stayed up just to watch it stream"},
    {"id": "o10", "text": "inflation got me eating instant noodles again 🍜 send help fr"},
    {"id": "o11", "text": "new gpu dropped and its already sold out scalpers ruin everything 😤"},
    {"id": "o12", "text": "election results coming in slow af refreshing every 5 sec 😩📱"},
    {"id": "o13", "text": "my team CHOKED again classic 🤡 every single year man"},
    {"id": "o14", "text": "crypto down again welp there goes my coffee money ☕📉"},
    {"id": "o15", "text": "found a bug in the app and they patched it in like an hour respect 👏"},
    {"id": "o16", "text": "summit this summit that nothing ever changes politicians be like 🙃"},
    {"id": "o17", "text": "marathon ppl r built different running 42k for fun?? nah 😅🏃"},
    {"id": "o18", "text": "interest rates again?? my landlord finna raise rent watch 😤🏠"},
    {"id": "o19", "text": "telescope pics are unreal the universe is HUGE we r so tiny 🔭"},
    {"id": "o20", "text": "data leak again great now my email on the dark web cool cool 😐"},
    {"id": "o21", "text": "transfer window szn my club signing nobody as usual 💸😭"},
    {"id": "o22", "text": "quantum computer did a thing scientists hyped i understood zero of it 🧪"},
    {"id": "o23", "text": "gas prices up AGAIN bro im walking from now on 🚶💨"},
    {"id": "o24", "text": "they recalled the car AFTER i bought it ofc they did 🚙🤦"},
]


def reference() -> List[Dict]:
    return [dict(x) for x in SEED_REFERENCE]


def ood() -> List[Dict]:
    return [dict(x) for x in SEED_OOD]


def reference_texts() -> List[str]:
    return [x["text"] for x in SEED_REFERENCE]


def reference_labels() -> List[int]:
    return [int(x["label"]) for x in SEED_REFERENCE]


def ood_texts() -> List[str]:
    return [x["text"] for x in SEED_OOD]


__all__ = ["SEED_REFERENCE", "SEED_OOD", "reference", "ood",
           "reference_texts", "reference_labels", "ood_texts"]
