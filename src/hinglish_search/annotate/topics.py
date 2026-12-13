"""The need prompts writers see.

A prompt describes a situation in everyday words. It must never name the thing to
look up, because a writer echoes what they read, and echoed wording flatters
keyword search. So prompts stay broad, avoid the words the documents use, and
carry no example queries, which would prime one person's spelling for everybody.

``domain`` is the area a prompt leans toward, used only to see how queries spread.
It is None for needs that reach across areas or fall outside the corpus. Those are
kept on purpose: real people ask them, and the benchmark needs about 50 queries
that the corpus cannot answer.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

from hinglish_search.schema import Doc, doc_to_text
from hinglish_search.text import tokenize

ECHO_RUN = 3  # words in a row shared with a document before a prompt counts as an echo


@dataclass(frozen=True)
class Topic:
    """A situation to remember, plus a few everyday cases that make it concrete.

    Hints follow the same rules as the prompt: plain life events, never the name of
    the thing to look up, never a sample query.
    """

    topic_id: str
    prompt: str
    domain: str | None = None
    hints: tuple[str, ...] = ()


def _topic(topic_id: str, prompt: str, domain: str | None, *hints: str) -> Topic:
    return Topic(topic_id, prompt, domain, hints)


TOPICS: tuple[Topic, ...] = (
    _topic(
        "money-back", "something went wrong with money you expected back", None,
        "money you were promised back has not arrived after many weeks",
        "less came back than you expected, and nobody explains why",
        "it went to an old bank account you no longer use",
    ),
    _topic(
        "own-case", "you badly want to find out where your own case stands", None,
        "you sent in a form or request and have heard nothing since",
        "a status page shows a word you do not understand",
        "you want to know how long it usually takes",
    ),
    _topic(
        "pay-cut", "a chunk of your pay was held back and you wonder if it returns", "tax",
        "your salary slip shows a cut you did not expect",
        "the bank kept part of your interest before paying you",
        "a client paid you less and said the rest went to the government",
    ),
    _topic(
        "yearly-papers", "the yearly paperwork about your earnings is near and you feel lost", "tax",
        "you have to fill the yearly form for the first time",
        "you do not know which form fits you or what papers you need",
        "the last day is close, or you already missed it",
    ),
    _topic(
        "scary-letter", "an official letter about your earnings arrived and it worries you", "tax",
        "it says your numbers differ from what they have",
        "it asks you to pay an amount you think is wrong",
        "it gives a deadline and you do not know how to reply",
    ),
    _topic(
        "side-money", "you made some extra money on the side and wonder what you owe", "tax",
        "you earn a little from tuitions, freelancing or a weekend job",
        "you made some money from shares or crypto",
        "rent comes in from a room you let out",
    ),
    _topic(
        "big-sale", "you sold something valuable and wonder whether the government wants a cut",
        "tax",
        "you sold a flat, a plot or some land",
        "you sold gold or shares you held for years",
        "you wonder if buying another home soon changes what you owe",
    ),
    _topic(
        "locked-out", "you cannot get into a government website you used last year", "tax",
        "you forgot the password and the reset message never comes",
        "you changed your phone number since you last logged in",
        "the site says your account is locked or not found",
    ),
    _topic(
        "late-relative", "someone in the family died and their money matters are unfinished", "tax",
        "you must sort out a parent's bank accounts after they passed away",
        "their yearly earnings paperwork is still pending",
        "money due to them is stuck and you are unsure who can claim it",
    ),
    _topic(
        "job-change", "you changed jobs midway and the salary papers look off", "tax",
        "both your previous company and the new one cut money from your salary",
        "the yearly salary paper from one company is missing or wrong",
        "you are unsure how to show two salaries for one year",
    ),
    _topic(
        "name-mismatch", "your name or birth date differs between two official records", "tax",
        "your name is spelt differently on two cards",
        "your birth date is wrong on one of them",
        "a form keeps getting rejected because the details do not match",
    ),
    _topic(
        "small-shop", "you run a tiny shop and want to keep within the rules", "tax",
        "you just opened a small shop or started selling online",
        "you are unsure which registrations you need",
        "you want to know what records to keep and for how long",
    ),
    _topic(
        "balance-drop", "your bank balance dropped and you cannot say why", "banking",
        "money left your account for a payment you never made",
        "the bank cut charges you do not understand",
        "your card was used somewhere you have never been",
    ),
    _topic(
        "fake-call", "somebody phoned pretending to be official and asked for your details",
        "banking",
        "the caller threatened to block your account unless you shared a code",
        "a message came with a link telling you to fill in your details again",
        "you already shared something and now you are scared",
    ),
    _topic(
        "stuck-payment", "you paid by phone, it said failed, yet the money seems gone", "banking",
        "the app said failed, but the money left your account",
        "the money went to the wrong person by mistake",
        "the shop says it never got your payment",
    ),
    _topic(
        "safe-savings", "you wonder how safe your savings really are", "banking",
        "you wonder what happens to your money if a bank shuts down",
        "someone promises returns that sound unreal",
        "you want to know which kinds of savings carry less risk",
    ),
    _topic(
        "borrowing", "you may borrow money soon and fear a hidden catch", "banking",
        "you want to borrow for a bike, a home or studies",
        "an app offers instant money and you are unsure it is genuine",
        "you worry about late fees or charges nobody told you about",
    ),
    _topic(
        "forgotten-bank", "you found an old passbook that you stopped using long ago", "banking",
        "you want to know if the money in it is still there",
        "you want to close that account or make it work again",
        "a relative had an account nobody has touched for years",
    ),
    _topic(
        "bank-ignores", "your bank keeps ignoring a problem you raised", "banking",
        "you told the branch and nothing happened",
        "weeks have passed and they keep saying it is being looked into",
        "you want to take it higher than the bank",
    ),
    _topic(
        "parent-phone", "you are teaching a parent to handle money on their phone safely",
        "banking",
        "they want to pay bills or send money from their phone",
        "you worry they will fall for a fraud call or message",
        "you want limits so one mistake cannot cost much",
    ),
    _topic(
        "trip-falls-apart", "your trip plan fell apart at the last minute", "air_travel",
        "your plane journey was cancelled hours before you were to leave",
        "you fell ill and cannot travel now",
        "the travel company moved your journey to another day",
    ),
    _topic(
        "airport-trouble", "you reached the airport and things went badly", "air_travel",
        "they did not let you board even though you had a booking",
        "you missed your next plane because the first one was late",
        "you were turned back at the counter over an ID or a paper",
    ),
    _topic(
        "missing-bags", "your bags never came out, or came out broken", "air_travel",
        "your bag did not arrive at the end of the journey",
        "your suitcase came out torn or broken",
        "something was missing from inside your bag",
    ),
    _topic(
        "new-dates", "you must travel on other dates and fear what it will cost", "air_travel",
        "you want to move your journey to a different day",
        "you want to know what the change will cost",
        "you are thinking of cancelling and want to know what you get back",
    ),
    _topic(
        "flying-family", "you are flying with an old parent or a small child and need help",
        "air_travel",
        "your parent needs a wheelchair at the airport",
        "you are flying with a baby and wonder what you can carry",
        "a child will travel alone, without you",
    ),
    _topic(
        "unused-seat", "you paid for a seat you never got to sit in", "air_travel",
        "you were moved to a lower class than you paid for",
        "you were stopped from boarding and your seat was given away",
        "you paid extra to pick a seat and did not get it",
    ),
    _topic(
        "flying-health", "a health problem makes flying hard for someone you care about",
        "air_travel",
        "a pregnant family member wants to travel",
        "someone needs oxygen, medicines or a stretcher on board",
        "someone had surgery recently and wonders if they can travel",
    ),
    _topic(
        "long-wait", "you sat waiting for hours and nobody told you anything", "air_travel",
        "your plane was late by hours with no update",
        "you were stuck inside the plane on the ground for a long time",
        "you wonder if you should get food, a hotel or money for the wait",
    ),
    _topic(
        "silent-office", "a government office has not replied to you for weeks", "grievances",
        "you applied for something and the office has gone quiet",
        "your letters and calls get no reply",
        "you want to push the matter to someone senior",
    ),
    _topic(
        "local-problem", "you want someone in authority to fix a problem near you", "grievances",
        "the road, drain or street lights near you are broken",
        "the water or power keeps failing in your area",
        "garbage is not picked up and nobody acts",
    ),
    _topic(
        "rude-official", "you are unhappy with how an official treated you", "grievances",
        "an officer asked you for a bribe",
        "someone at a counter was rude or refused to help",
        "you want to report it without getting into trouble",
    ),
    _topic(
        "family-help", "you heard the government helps with something and wonder if your family fits",
        "schemes",
        "you heard there is help for families with low income",
        "you want to know if your family can apply",
        "you want to know what papers you need to apply",
    ),
    _topic(
        "farm-season", "someone in your family who farms needs support this season", "schemes",
        "they need money to buy seeds or fertiliser",
        "the crop was ruined by too much rain or none at all",
        "they want advice on prices or what to plant",
    ),
    _topic(
        "old-age-income", "an older relative needs steady income after they stop working",
        "schemes",
        "a parent is retiring and will have no regular income",
        "you want to know what monthly support older people can get",
        "payments to an elderly relative stopped suddenly",
    ),
    _topic(
        "study-costs", "a student at home needs help paying for studies", "schemes",
        "a student needs money for college fees",
        "you want to know what help exists for students",
        "a student needs a laptop or books the family cannot afford",
    ),
    _topic(
        "mother-child", "a new mother or a small child at home needs support", "schemes",
        "someone at home is pregnant and you want to know what help exists",
        "a newborn needs vaccines or check-ups",
        "you heard mothers get some money after a birth",
    ),
    _topic(
        "income-dropped", "the money coming in fell suddenly; you are hunting for a way through",
        "schemes",
        "someone lost a job and the family is struggling",
        "a small business shut down and bills are piling up",
        "you are looking for any support while you find work",
    ),
    _topic(
        "phone-trouble", "your mobile connection or its bill is giving you trouble", None,
        "your bill or recharge took more money than it should have",
        "you were charged for a pack or service you never asked for",
        "your network keeps dropping, or you want to switch company but keep your number",
    ),
    _topic(
        "online-order", "something you ordered online came wrong or never came", None,
        "the item came damaged or different from the picture",
        "the order never arrived but the app shows it delivered",
        "the seller will not take it back or return your money",
    ),
    _topic(
        "id-papers", "you need an identity paper made or corrected", None,
        "you need a new card made for a child",
        "you moved house and your card still shows the old address",
        "you lost a card and need a copy",
    ),
    _topic(
        "medical-bills", "a hospital bill or health cover is troubling your family", None,
        "the hospital bill is far higher than you were told",
        "the health cover company refused to pay",
        "you want to know about free or cheaper treatment",
    ),
    _topic(
        "rail-road", "a train or bus journey went wrong", None,
        "your train was cancelled or very late",
        "you want your money back for a train you did not take",
        "a bus or train staff member misbehaved",
    ),
    _topic("tax-must-file", "you wonder whether you must file a return at all this year", "tax", "your salary was low but you earned some interest", "you have no idea if your income is above the limit", "a friend says you never need to file if you are young"),
    _topic("tax-house-interest", "you pay interest on your house and want to know what you can subtract", "tax", "the bank statement shows the yearly interest on your house", "you live in the house you bought", "a flat you rent out also has interest"),
    _topic("tax-shares-profit", "you sold shares and wonder how the profit is treated", "tax", "you sold them after only a few months", "a company paid you a share of its profit", "you have an online trading account"),
    _topic("tax-client-abroad", "a client abroad paid you and you wonder what to report", "tax", "the money came in dollars through a bank transfer", "you work from home for a foreign company", "you are not sure which form to fill"),
    _topic("tax-parent-monthly", "your parent gets monthly money and wonders whether they must file", "tax", "they get it every month from an old job", "the bank cut some money in the year", "they have never filed before"),
    _topic("tax-big-gift", "a relative gave you a large gift and you wonder if it is taxable", "tax", "your uncle gave you a big amount for your wedding", "you received it through a bank transfer", "you are not sure whether anyone must be told"),
    _topic("tax-option-choice", "you are unsure which option suits your salary best at year end", "tax", "your employer asked you to choose one", "you saw confusing charts online", "you want the option that keeps more money"),
    _topic("tax-missed-date", "you missed the filing date and want to know the next step", "tax", "the date passed last month and you forgot", "you have all the papers ready", "you worry about a penalty"),
    _topic("tax-second-house", "you bought a second house and wonder what changes for you", "tax", "you now own two homes", "one of them is rented out", "the bank asks for proof of the new property"),
    _topic("bank-savings-charge", "your savings account shows a charge you never agreed to", "banking", "a monthly fee was taken without notice", "the charge started this month", "the branch says it is a standard fee"),
    _topic("bank-branch-move", "you want to move your account to a branch in another city", "banking", "you shifted jobs to another city", "the current branch is far away", "you wonder whether you lose anything by moving"),
    _topic("bank-lost-card", "you lost your debit card and want to stop anyone using it", "banking", "the card slipped out during a journey", "someone may have seen the card number", "you cannot reach the branch today"),
    _topic("bank-fresh-papers", "your bank wants fresh photos and papers again", "banking", "they asked for a new selfie", "they said your records are old", "you wonder how often this happens"),
    _topic("bank-nominee", "you want to name someone to receive your savings if something happens", "banking", "you want your spouse to get the money", "you are unsure how to add a name", "the form asks for the other person's details"),
    _topic("bank-matured-plan", "an old savings plan matured and nobody told you", "banking", "the paper receipt is in a drawer", "the bank says the money was never claimed", "years have passed since it matured"),
    _topic("bank-send-abroad", "you need to send money abroad to a family member", "banking", "your son studies in another country", "the amount is large", "you are not sure what papers the bank needs"),
    _topic("bank-cheque-bounced", "a cheque bounced and you do not know why", "banking", "you had enough money in the account", "the bank charged a penalty", "the other side says the cheque never arrived"),
    _topic("bank-fund-dropped", "a fund you invested in has dropped and you want to know your options", "banking", "the value fell after a few months", "you were told it was safe", "you want to know whether to wait or sell"),
    _topic("bank-app-login", "your bank app will not log in after you changed your phone", "banking", "the new phone has a different number", "the app sends a code that never arrives", "you need to see your money today"),
    _topic("air-overnight-delay", "your journey was delayed overnight and nobody gave you food", "air_travel", "the reason given was a technical problem", "you are in a city with no hotel booked", "you spent your own money on meals"),
    _topic("air-offloaded", "you were stopped from boarding even though you had a confirmed seat", "air_travel", "the crew said the plane was full", "you were made to wait at the gate", "you were travelling with a small child"),
    _topic("air-name-spelling", "the name on your booking has a spelling mistake", "air_travel", "one letter in the name is wrong", "your passport shows a different spelling", "you must fix it before the trip"),
    _topic("air-bag-lost-cash", "your bag is lost and you need money for clothes", "air_travel", "the bag has not come back for two days", "you bought clothes at the airport", "you are unsure how much they will pay"),
    _topic("air-medicine-carry", "you need to carry medicine on a plane and are unsure of the rules", "air_travel", "you take a daily injection", "the medicine is a large syrup bottle", "you worry about the security check"),
    _topic("air-family-cancel", "you cancelled a trip because a family member fell ill", "air_travel", "they were admitted to hospital", "you want back money for the unused seat", "the company says you must pay a fee"),
    _topic("air-voucher-only", "your journey was cancelled and you were offered only a voucher", "air_travel", "you wanted your money back, not a voucher", "the voucher expires soon", "you are not sure what your rights are"),
    _topic("air-child-alone", "your child is travelling alone and you need to know the rules", "air_travel", "the child is ten years old", "you will drop them at the airport", "you want someone to meet them at the other end"),
    _topic("grv-counter-ping", "a government office keeps sending you to another counter", "grievances", "each counter says it is not their work", "you have been going for weeks", "you want one person to handle your matter"),
    _topic("grv-road-hole", "the council has not fixed a dangerous road near your home", "grievances", "there is a deep pothole near the school", "people have fallen off their bikes", "you have already written a letter"),
    _topic("grv-hospital-charge", "a public hospital charged you for something that should be free", "grievances", "the receipt has an unexpected amount", "a staff member asked for money", "you want the amount back"),
    _topic("grv-school-donation", "a school asked for money for admission", "grievances", "the principal called it a donation", "you have the admission letter", "you worry your child will be punished"),
    _topic("grv-cash-only", "a government officer will not process your file without cash", "grievances", "the counter asked for cash in hand", "no receipt is given", "all your papers are ready"),
    _topic("grv-closed-unheard", "your written request was closed without anyone calling you", "grievances", "the status page says closed", "nobody explained why", "you want the case reopened"),
    _topic("grv-portal-rejected", "a government portal shows your application as rejected with no reason", "grievances", "the page shows a rejection but no explanation", "you were eligible last year", "you want to know who can review it"),
    _topic("sch-health-card", "you wonder if a government health card covers your father's operation", "schemes", "he needs a heart operation", "the hospital asks for a card number", "you do not know which hospitals accept it"),
    _topic("sch-sports-academy", "your daughter needs help paying for a sports academy", "schemes", "she is very good at football", "the academy fees are high", "you do not know who to ask"),
    _topic("sch-village-net", "your village wants a shared internet connection", "schemes", "the school internet is too slow", "a local group wants to apply together", "you want to know who pays for it"),
    _topic("sch-toilet-help", "your house has no toilet and you want help building one", "schemes", "the family uses an open field", "you cannot afford the cost yourself", "the local office asked for papers"),
    _topic("sch-women-group", "a women's group wants money to start a small business", "schemes", "they have a sewing machine but no working money", "they need training first", "they have no land papers"),
    _topic("sch-workshop-machine", "you run a small workshop and want help buying a machine", "schemes", "the machine costs more than your savings", "a neighbour got help last year", "you have nothing to offer as security"),
    _topic("sch-house-build", "your family wants to build a house but has little money", "schemes", "the plot is in the family's name", "the current house is damaged by rain", "you heard there is help for families like yours"),
    _topic("sch-forest-produce", "a family that collects forest produce wants a fair price for it", "schemes", "middlemen pay them very little", "they have no storage place", "they heard the government buys such produce"),
    _topic("sch-scholarship-late", "your scholarship money has not arrived for months", "schemes", "the college says it was sent", "you have submitted all the forms", "you cannot pay the hostel fees"),
    _topic("sch-wheelchair-help", "a disabled family member needs a wheelchair and money for it", "schemes", "the wheelchair costs more than you can pay", "you heard some help exists", "you do not know where to apply"),
    _topic("misc-spam-calls", "spam calls keep coming all day", None, "telemarketers call during meals", "the number is registered but calls still come", "you do not know what to do"),
    _topic("misc-sim-lost", "your SIM stopped working and you need a new one", None, "you lost the phone with the old one", "the shop asks for an ID proof", "you need the number back"),
    _topic("misc-fake-delivery", "a delivery was marked done but never reached you", None, "the app shows a photo of an empty door", "the courier says the address was wrong", "the item cost a lot"),
    _topic("misc-forgotten-subscription", "you keep paying for a subscription you forgot to cancel", None, "the amount is taken every month", "the app has no cancel button", "you want past payments returned"),
    _topic("misc-address-proof", "you need proof of address but the bills are in someone else's name", None, "you live with a relative", "you need an address for a new connection", "the office asks for two papers"),
    _topic("misc-birth-certificate", "your child's birth certificate has a wrong name", None, "school admission is coming up", "the spelling in the paper is wrong", "you want it corrected quickly"),
    _topic("misc-cheaper-medicine", "you need a costly medicine and want a cheaper version", None, "the doctor wrote a brand name", "the same salt is sold cheaper", "you worry about the quality"),
    _topic("misc-surgery-cover", "you want to know if an operation is covered before you agree", None, "the hospital says it is not in the plan", "you have a health card", "the doctor says it is urgent"),
    _topic("misc-bus-stop", "a bus driver refused to stop where you asked", None, "you were left at a far stop at night", "the driver laughed at you", "you want to report it"),
    _topic("misc-seat-given", "your reserved train seat was given to someone else", None, "the checker did not check your seat", "you had a waiting list number", "you want your money back"),
    _topic("misc-power-cut", "the power was cut even though you paid last month", None, "the office says the payment is not recorded", "you have the receipt", "you need the power back today"),
    _topic("misc-phone-bill-name", "you want to change the name on your phone bill after a marriage", None, "the bill still has your old name", "the shop wants papers from you", "the bill comes to your home"),
    _topic("misc-ration-members", "your ration card has the wrong number of family members", None, "a child was born and not added", "the shop gives less grain", "you want to fix the card"),
    _topic("misc-voter-address", "your address on the voter list is out of date", None, "you moved house last year", "your parents still live on the old address", "you want to vote where you live now"),
)  # fmt: skip


def topic_by_id(topic_id: str) -> Topic | None:
    return next((topic for topic in TOPICS if topic.topic_id == topic_id), None)


def topics_for(writer: str) -> list[Topic]:
    """Every topic, in an order of this writer's own.

    Without this, everyone would start at the top of the list and the early topics
    would crowd out the rest.
    """

    def order(topic: Topic) -> bytes:
        return hashlib.sha256(f"{writer}:{topic.topic_id}".encode()).digest()

    return sorted(TOPICS, key=order)


def _runs(words: list[str], size: int) -> set[tuple[str, ...]]:
    return {tuple(words[start : start + size]) for start in range(len(words) - size + 1)}


def topic_echoes(docs: Iterable[Doc], run: int = ECHO_RUN) -> list[tuple[str, str]]:
    """Prompts that share a run of words with a document, with the words they share.

    The corpus can change after these prompts are written, so this is checked in
    the coverage report rather than once by hand.
    """
    wanted: dict[tuple[str, ...], str] = {}
    for topic in TOPICS:
        for line in (topic.prompt, *topic.hints):
            for words in _runs(tokenize(line), run):
                wanted.setdefault(words, topic.topic_id)

    found: set[tuple[str, str]] = set()
    for doc in docs:
        for words in _runs(tokenize(doc_to_text(doc)), run):
            if words in wanted:
                found.add((wanted[words], " ".join(words)))
    return sorted(found)
