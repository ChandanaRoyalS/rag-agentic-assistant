"""Documents generated from each product's feature table.

Per feature: two how-to articles, one FAQ, and two troubleshooting articles.
Per product: twelve release notes and four reference pages.
"""

from __future__ import annotations

from collections.abc import Iterator

from rag_assistant.corpus.model import (
    Bullets,
    Document,
    Fact,
    Note,
    Paragraph,
    Section,
    Steps,
    Table,
    iso_date,
    number,
    pick,
    section,
)
from rag_assistant.corpus.world import (
    DOMAIN,
    DOWNGRADE_GRACE_DAYS,
    HELP_URL,
    PLAN_MULTIPLIER,
    PLANS,
    PRODUCTS,
    REGIONS,
    RELEASE_MONTHS,
    SUPPORT_EMAIL,
    Feature,
    Product,
    failure_code,
    failure_mode,
    limit_code,
)

MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def cap(text: str) -> str:
    return text[0].upper() + text[1:]


def plans_from(plan: int) -> str:
    return f"the {PLANS[plan]} plan" + (" and higher" if plan < len(PLANS) - 1 else "")


def _limit_table(feature: Feature) -> Table:
    rows = tuple((PLANS[i], feature.limit_text(i)) for i in range(len(PLANS)))
    return Table(("Plan", f"Maximum {feature.plural}"), rows)


def _limit_fact(product: Product, feature: Feature, plan: int, heading: str) -> Fact:
    return Fact(
        heading,
        f"How many {feature.plural} can a workspace on the {PLANS[plan]} plan have "
        f"in {product.full_name}?",
        feature.limit_text(plan),
    )


def _a_plan_with(feature: Feature, *key: object) -> int:
    """A plan that includes the feature, chosen deterministically."""
    return pick(range(feature.min_plan, len(PLANS)), feature.key, *key)


def _restore_days(product: Product, feature: Feature) -> int:
    return pick((7, 14, 30), product.key, feature.key, "restore")


# --------------------------------------------------------------------------- #
# How-to
# --------------------------------------------------------------------------- #


def howto_create(product: Product, index: int, feature: Feature) -> Document:
    name = product.full_name
    active = pick(("right away", "within 1 minute", "within 5 minutes"), product.key, feature.key)
    plan = _a_plan_with(feature, "create")
    return Document(
        doc_id=f"howto-{product.key}-{feature.key}-create",
        title=f"Create a {feature.singular} in {name}",
        doc_type="how-to",
        product=product.key,
        region="global",
        version="1",
        effective=iso_date(2026, product.key, feature.key, "create"),
        updated=iso_date(2026, product.key, feature.key, "create"),
        summary=(
            f"{cap(feature.plural)} let you {feature.purpose}. "
            f"This article shows how to create one in {name}."
        ),
        sections=(
            section(
                "Before you begin",
                Bullets(
                    (
                        f"{cap(feature.plural)} are available on {plans_from(feature.min_plan)}.",
                        f"You need the {feature.role} role or higher.",
                        f"Your plan limits how many {feature.plural} a workspace can have. "
                        "See Limits below.",
                    )
                ),
            ),
            section(
                "Steps",
                Steps(
                    (
                        f"Open **{feature.path}**.",
                        f"Select **New {feature.singular}**.",
                        f"Enter the **{feature.fields[0]}**.",
                        f"Set **{feature.fields[1]}** and **{feature.fields[2]}**.",
                        "Select **Save**.",
                    )
                ),
                Paragraph(f"The new {feature.singular} is active {active}."),
            ),
            section(
                "Limits",
                _limit_table(feature),
                Paragraph(
                    f"When the workspace reaches its limit, {name} shows error "
                    f"{limit_code(product, index)} and does not save the new {feature.singular}."
                ),
            ),
            section(
                "Related articles",
                Bullets(
                    (
                        f"Edit, pause or delete a {feature.singular} in {name}",
                        f"{cap(feature.plural)} in {name}: frequently asked questions",
                        f"{name} limits by plan",
                    )
                ),
            ),
        ),
        facts=(
            _limit_fact(product, feature, plan, "Limits"),
            Fact(
                "Before you begin",
                f"Which role is needed to create {feature.plural} in {name}?",
                feature.role,
            ),
        ),
    )


def howto_manage(product: Product, index: int, feature: Feature) -> Document:
    name = product.full_name
    days = _restore_days(product, feature)
    return Document(
        doc_id=f"howto-{product.key}-{feature.key}-manage",
        title=f"Edit, pause or delete a {feature.singular} in {name}",
        doc_type="how-to",
        product=product.key,
        region="global",
        version="1",
        effective=iso_date(2026, product.key, feature.key, "manage"),
        updated=iso_date(2026, product.key, feature.key, "manage"),
        summary=(
            f"This article explains how to change, pause and remove {feature.plural} "
            f"in {name}, and what happens to a {feature.singular} after it is deleted."
        ),
        sections=(
            section(
                f"Edit a {feature.singular}",
                Steps(
                    (
                        f"Open **{feature.path}**.",
                        f"Select the {feature.singular} you want to change.",
                        f"Update **{feature.fields[0]}**, **{feature.fields[1]}** or "
                        f"**{feature.fields[2]}**.",
                        "Select **Save**.",
                    )
                ),
                Paragraph(
                    f"Edits apply to new activity only. Work that already used the "
                    f"{feature.singular} is not changed."
                ),
            ),
            section(
                f"Pause a {feature.singular}",
                Paragraph(
                    f"Open the {feature.singular} and turn off **Active**. A paused "
                    f"{feature.singular} keeps its settings and still counts toward your plan limit."
                ),
            ),
            section(
                f"Delete a {feature.singular}",
                Steps(
                    (
                        f"Open **{feature.path}**.",
                        f"Select the menu next to the {feature.singular} and choose **Delete**.",
                        "Confirm the deletion.",
                    )
                ),
                Paragraph(
                    f"A deleted {feature.singular} stops counting toward your limit immediately. "
                    f"It can be restored from **{feature.path} > Deleted** for {days} days, "
                    "after which it is removed permanently."
                ),
                Note(
                    f"Only the {feature.role} role or higher can delete {feature.plural}. "
                    "Every change is recorded in the audit log."
                ),
            ),
        ),
        facts=(
            Fact(
                f"Delete a {feature.singular}",
                f"For how long can a deleted {feature.singular} be restored in {name}?",
                f"{days} days",
            ),
        ),
    )


# --------------------------------------------------------------------------- #
# FAQ
# --------------------------------------------------------------------------- #


def faq_feature(product: Product, index: int, feature: Feature) -> Document:
    name = product.full_name
    limits = ", ".join(
        f"{feature.limit_text(i)} on {PLANS[i]}" for i in range(feature.min_plan, len(PLANS))
    )
    mode = failure_mode(index)
    meaning = {
        "permission": f"your account lacks the {feature.role} role",
        "validation": f"a required field of the {feature.singular} is missing or too long",
        "timeout": f"the {feature.singular} took too long to process",
        "conflict": f"someone else saved the {feature.singular} while you were editing it",
    }[mode]
    q_plans = f"Which plans include {feature.plural}?"
    q_count = f"How many {feature.plural} can we have?"
    q_who = f"Who can create or change {feature.plural}?"
    q_limit = "What happens when we reach the limit?"
    q_code = f"What does error {failure_code(product, index)} mean?"
    q_down = f"What happens to our {feature.plural} if we downgrade?"
    return Document(
        doc_id=f"faq-{product.key}-{feature.key}",
        title=f"{cap(feature.plural)} in {name}: frequently asked questions",
        doc_type="faq",
        product=product.key,
        region="global",
        version="1",
        effective=iso_date(2026, product.key, feature.key, "faq"),
        updated=iso_date(2026, product.key, feature.key, "faq"),
        summary=f"Short answers to common questions about {feature.plural} in {name}.",
        sections=(
            section(
                q_plans,
                Paragraph(f"{cap(feature.plural)} are included in {plans_from(feature.min_plan)}."),
            ),
            section(q_count, Paragraph(f"The limit depends on your plan: {limits}.")),
            section(
                q_who,
                Paragraph(
                    f"Anyone with the {feature.role} role or higher. Owners can change roles "
                    "under **Settings > Members > Roles**."
                ),
            ),
            section(
                q_limit,
                Paragraph(
                    f"{name} shows error {limit_code(product, index)} and does not save the new "
                    f"{feature.singular}. Existing {feature.plural} keep working. Delete one you "
                    "no longer need or upgrade your plan."
                ),
            ),
            section(
                q_code,
                Paragraph(
                    f"It means {meaning}. The troubleshooting article for "
                    f"{failure_code(product, index)} lists the steps to fix it."
                ),
            ),
            section(
                q_down,
                Paragraph(
                    f"Nothing is deleted. {cap(feature.plural)} over the new plan limit are kept "
                    f"read-only for {DOWNGRADE_GRACE_DAYS} days so you can decide which to keep."
                ),
            ),
        ),
        facts=(
            Fact(
                q_plans,
                f"What is the lowest plan that includes {feature.plural} in {name}?",
                PLANS[feature.min_plan],
            ),
            Fact(
                q_limit,
                f"Which error does {name} show when the {feature.singular} limit is reached?",
                limit_code(product, index),
            ),
        ),
    )


# --------------------------------------------------------------------------- #
# Troubleshooting
# --------------------------------------------------------------------------- #


def _escalation(code: str, severity: int) -> tuple[Paragraph, ...]:
    return (
        Paragraph(
            f"Contact support at {SUPPORT_EMAIL} and include the error code {code}, your "
            "workspace URL and the time the error appeared. Reports for this error are "
            f"handled as severity {severity}."
        ),
    )


def ts_limit(product: Product, index: int, feature: Feature) -> Document:
    name = product.full_name
    code = limit_code(product, index)
    plan = _a_plan_with(feature, "limit")
    return Document(
        doc_id=f"ts-{code.lower()}",
        title=f"{code}: {cap(feature.singular)} limit reached",
        doc_type="troubleshooting",
        product=product.key,
        region="global",
        version="1",
        effective=iso_date(2026, code),
        updated=iso_date(2026, code),
        summary=f"{name} shows error {code} when you try to create a new {feature.singular}.",
        sections=(
            section(
                "Symptoms",
                Paragraph(
                    f"Saving a new {feature.singular} fails with the message "
                    f"{code}: {cap(feature.singular)} limit reached."
                ),
            ),
            section(
                "Cause",
                Paragraph(
                    f"The workspace already has the maximum number of {feature.plural} "
                    "allowed by its plan."
                ),
                _limit_table(feature),
            ),
            section(
                "Resolution",
                Bullets(
                    (
                        f"Delete {feature.plural} you no longer use. A deleted "
                        f"{feature.singular} stops counting toward the limit immediately.",
                        "Upgrade the workspace plan under **Settings > Billing > Plan**. "
                        "The higher limit applies as soon as the upgrade is confirmed.",
                        "On the Enterprise plan, ask your account manager for a higher limit. "
                        "Requests are reviewed within 3 business days.",
                    )
                ),
                Note(f"Existing {feature.plural} keep working while you are at the limit."),
            ),
            section("If the problem continues", *_escalation(code, 3)),
        ),
        facts=(_limit_fact(product, feature, plan, "Cause"),),
    )


def ts_failure(product: Product, index: int, feature: Feature) -> Document:
    name = product.full_name
    code = failure_code(product, index)
    mode = failure_mode(index)
    key = (product.key, feature.key, mode)
    facts: tuple[Fact, ...]
    steps: tuple[str, ...]
    if mode == "permission":
        minutes = pick((5, 10, 15), *key)
        headline = f"You do not have permission to manage {feature.plural}"
        cause = (
            f"Your account does not have the {feature.role} role, which is required to manage "
            f"{feature.plural}. The error can also appear shortly after a role change, because "
            f"role changes take up to {minutes} minutes to apply."
        )
        steps = (
            "Ask a workspace Owner to open **Settings > Members > Roles**.",
            f"Have them assign you the **{feature.role}** role.",
            f"Wait up to {minutes} minutes, then sign out and sign in again.",
            "Try the change again.",
        )
        facts = (
            Fact(
                "Cause",
                f"How long can a role change take to apply before you can manage "
                f"{feature.plural} in {name}?",
                f"{minutes} minutes",
            ),
        )
        severity = 3
    elif mode == "validation":
        length = pick((80, 120, 200, 255), *key)
        headline = f"The {feature.singular} could not be saved"
        cause = (
            f"The **{feature.fields[0]}** is empty or longer than {length} characters, or "
            f"**{feature.fields[1]}** contains a value that is not allowed."
        )
        steps = (
            f"Shorten the **{feature.fields[0]}** to {length} characters or fewer.",
            f"Check that **{feature.fields[1]}** is filled in and uses a value from the list.",
            "Select **Save** again.",
        )
        facts = (
            Fact(
                "Cause",
                f"What is the maximum length of the {feature.fields[0]} of a "
                f"{feature.singular} in {name}?",
                f"{length} characters",
            ),
        )
        severity = 3
    elif mode == "timeout":
        seconds = pick((30, 45, 60, 90), *key)
        retries = pick((2, 3, 5), *key, "retries")
        headline = f"The {feature.singular} timed out"
        cause = (
            f"The operation did not finish within {seconds} seconds. {name} retries "
            f"automatically {retries} times, 1 minute apart, before it reports this error."
        )
        steps = (
            f"Check {HELP_URL}/status for an open incident.",
            f"If the {feature.singular} handles a large amount of data, split it into "
            "smaller parts.",
            "Wait 10 minutes and try again.",
        )
        facts = (
            Fact(
                "Cause",
                f"After how many seconds does a {feature.singular} operation time out in {name}?",
                f"{seconds} seconds",
            ),
            Fact(
                "Cause",
                f"How many times does {name} retry a {feature.singular} operation that timed out?",
                f"{retries} times",
            ),
        )
        severity = 2
    else:
        minutes = pick((5, 10, 15), *key)
        headline = f"The {feature.singular} was changed by someone else"
        cause = (
            f"Another person saved the same {feature.singular} while you were editing it. "
            f"To prevent lost work, a {feature.singular} is locked for {minutes} minutes "
            "after each save."
        )
        steps = (
            "Copy your unsaved changes somewhere safe.",
            f"Reload the page to load the latest version of the {feature.singular}.",
            f"Wait {minutes} minutes, or ask the other editor to finish.",
            "Apply your changes again and select **Save**.",
        )
        facts = (
            Fact(
                "Cause",
                f"For how long is a {feature.singular} locked after a save in {name}?",
                f"{minutes} minutes",
            ),
        )
        severity = 3
    return Document(
        doc_id=f"ts-{code.lower()}",
        title=f"{code}: {headline}",
        doc_type="troubleshooting",
        product=product.key,
        region="global",
        version="1",
        effective=iso_date(2026, code),
        updated=iso_date(2026, code),
        summary=(
            f"{name} shows error {code} when you create, edit or delete a {feature.singular}."
        ),
        sections=(
            section(
                "Symptoms",
                Paragraph(
                    f"The change to the {feature.singular} is not saved and {name} shows "
                    f"the message {code}: {headline}."
                ),
            ),
            section("Cause", Paragraph(cause)),
            section("Resolution", Steps(steps)),
            section("If the problem continues", *_escalation(code, severity)),
            section(
                "Applies to",
                Bullets(
                    (
                        f"Product: {name}",
                        f"Plans: {plans_from(feature.min_plan)}",
                        f"Setting: {feature.path}",
                    )
                ),
            ),
        ),
        facts=facts,
    )


# --------------------------------------------------------------------------- #
# Release notes
# --------------------------------------------------------------------------- #

_NEW = (
    "You can now duplicate a {singular} from **{path}**.",
    "{Plural} can be exported to CSV from **{path}**.",
    "The list of {plural} can be filtered by owner and by last-changed date.",
    "Each {singular} now shows who changed it last and when.",
)
_GENERAL_NEW = (
    "Keyboard shortcuts are listed under **Help > Shortcuts**.",
    "Workspace search now includes archived items.",
    "Admins can set a default time zone for new members.",
    "The mobile app shows notifications for mentions.",
    "Tables remember the columns you chose.",
)
_GENERAL_FIXED = (
    "Fixed a layout problem in the sidebar at narrow window sizes.",
    "Fixed dates showing in the wrong time zone in exported files.",
    "Fixed a delay of several minutes before new members appeared in lists.",
    "Fixed an error when pasting text that contained emoji.",
    "Fixed pagination skipping an item when the list changed while open.",
)
_FIXED_BY_MODE = {
    "permission": "appeared for members who already had the {role} role",
    "validation": "appeared when the {field} contained accented characters",
    "timeout": "appeared during the nightly maintenance job",
    "conflict": "appeared when the same person saved twice in quick succession",
}


def release_note(product: Product, position: int, year: int, month: int) -> Document:
    name = product.full_name
    version = f"{year}.{month:02d}"
    date = f"{year}-{month:02d}-{number(3, 26, product.key, year, month):02d}"
    features = product.features
    new_f = features[position % len(features)]
    improved_i = (position + 3) % len(features)
    improved_f = features[improved_i]
    fixed_i = (position + 5) % len(features)
    fixed_f = features[fixed_i]

    plan = _a_plan_with(improved_f, "release", version)
    new_limit = improved_f.limit(plan)
    facts = [
        Fact("Release", f"When was version {version} of {name} released?", date),
    ]
    if new_limit is not None and new_limit >= 2:
        improved = (
            f"The {PLANS[plan]} plan limit for {improved_f.plural} increased from "
            f"{new_limit // 2:,} to {new_limit:,}."
        )
        facts.append(
            Fact(
                "Improved",
                f"In version {version} of {name}, what did the {PLANS[plan]} plan limit for "
                f"{improved_f.plural} increase to?",
                f"{new_limit:,}",
            )
        )
    else:
        improved = f"Saving a {improved_f.singular} is about 40% faster."
    fixed = "Fixed an issue where error {code} {what}.".format(
        code=failure_code(product, fixed_i),
        what=_FIXED_BY_MODE[failure_mode(fixed_i)].format(
            role=fixed_f.role, field=fixed_f.fields[0]
        ),
    )
    first_region = pick(REGIONS, product.key, version)
    days = number(2, 5, product.key, version, "rollout")
    return Document(
        doc_id=f"rn-{product.key}-{year}-{month:02d}",
        title=f"{name} release notes: {MONTH_NAMES[month - 1]} {year}",
        doc_type="release-note",
        product=product.key,
        region="global",
        version=version,
        effective=date,
        updated=date,
        summary=f"Version {version} of {name} was released on {date}.",
        sections=(
            section(
                "Release",
                Paragraph(
                    f"Version {version} was released on {date}. It reached every data region "
                    f"within {days} days, starting with {first_region.data_region}."
                ),
            ),
            section(
                "New",
                Bullets(
                    (
                        pick(_NEW, product.key, version).format(
                            singular=new_f.singular,
                            plural=new_f.plural,
                            Plural=cap(new_f.plural),
                            path=new_f.path,
                        ),
                        pick(_GENERAL_NEW, product.key, version, "general"),
                    )
                ),
            ),
            section("Improved", Bullets((improved,))),
            section(
                "Fixed",
                Bullets((fixed, pick(_GENERAL_FIXED, product.key, version, "fixed"))),
            ),
        ),
        facts=tuple(facts),
    )


# --------------------------------------------------------------------------- #
# Reference
# --------------------------------------------------------------------------- #


def _reference(
    product: Product,
    slug: str,
    title: str,
    summary: str,
    sections: tuple[Section, ...],
    facts: tuple[Fact, ...] = (),
) -> Document:
    return Document(
        doc_id=f"ref-{product.key}-{slug}",
        title=title,
        doc_type="reference",
        product=product.key,
        region="global",
        version="1",
        effective=iso_date(2026, product.key, slug),
        updated=iso_date(2026, product.key, slug),
        summary=summary,
        sections=sections,
        facts=facts,
    )


def ref_limits(product: Product) -> Document:
    name = product.full_name
    rows = tuple(
        (cap(f.plural), *(f.limit_text(i) for i in range(len(PLANS)))) for f in product.features
    )
    chosen = pick(product.features, product.key, "limits-fact")
    plan = _a_plan_with(chosen, "limits-ref")
    return _reference(
        product,
        "limits",
        f"{name} limits by plan",
        f"The maximum number of each item a workspace can have in {name}, by plan.",
        sections=(
            section("Limits", Table(("Item", *PLANS), rows)),
            section(
                "How limits work",
                Bullets(
                    (
                        "Limits apply to the whole workspace, not to each member.",
                        "Paused items count toward the limit. Deleted items do not.",
                        f"After a downgrade, items over the new limit are kept read-only for "
                        f"{DOWNGRADE_GRACE_DAYS} days.",
                    )
                ),
            ),
        ),
        facts=(_limit_fact(product, chosen, plan, "Limits"),),
    )


def ref_plans(product: Product) -> Document:
    name = product.full_name
    rows = tuple(
        (cap(f.plural), plans_from(f.min_plan).removeprefix("the "), f.role, f.path)
        for f in product.features
    )
    enterprise_only = [f for f in product.features if f.min_plan == len(PLANS) - 1]
    business_up = [f for f in product.features if f.min_plan == 2]
    notes = [f"{name} is {product.tagline}."]
    if business_up:
        notes.append(
            "Available from the Business plan: " + ", ".join(f.plural for f in business_up) + "."
        )
    if enterprise_only:
        notes.append(
            "Available on the Enterprise plan only: "
            + ", ".join(f.plural for f in enterprise_only)
            + "."
        )
    return _reference(
        product,
        "plans",
        f"{name} features by plan and role",
        f"Which plan includes each {name} feature and which role can manage it.",
        sections=(
            section("Overview", Paragraph(" ".join(notes))),
            section(
                "Features",
                Table(("Feature", "Available on", "Role needed", "Where to find it"), rows),
            ),
        ),
    )


def ref_errors(product: Product) -> Document:
    name = product.full_name
    rows: list[tuple[str, ...]] = []
    for i, f in enumerate(product.features):
        rows.append((limit_code(product, i), f"{cap(f.singular)} limit reached", "Plan limit"))
        rows.append(
            (failure_code(product, i), f"Problem saving a {f.singular}", cap(failure_mode(i)))
        )
    return _reference(
        product,
        "error-codes",
        f"{name} error codes",
        f"Every error code {name} can show, with its meaning.",
        sections=(
            section(
                "How to read a code",
                Paragraph(
                    f"Codes start with {product.prefix}. Codes in the 4200 range mean a plan "
                    "limit was reached, 4300 a missing permission, 4400 invalid input, "
                    "4500 a timeout and 4900 an editing conflict."
                ),
            ),
            section("Codes", Table(("Code", "Meaning", "Type"), tuple(rows))),
        ),
    )


def ref_api(product: Product) -> Document:
    name = product.full_name
    rates = tuple(product.api_base_rpm * m for m in PLAN_MULTIPLIER)
    rows = tuple((PLANS[i], f"{rates[i]:,}", f"{rates[i] // 4:,}") for i in range(len(PLANS)))
    plan = pick(range(len(PLANS)), product.key, "api-fact")
    return _reference(
        product,
        "api",
        f"{name} API rate limits",
        f"Request limits, pagination and authentication for the {name} API.",
        sections=(
            section(
                "Base URL",
                Paragraph(f"All requests go to https://api.{DOMAIN}/{product.key}/v2."),
            ),
            section(
                "Rate limits",
                Table(("Plan", "Requests per minute", "Burst in 10 seconds"), rows),
                Paragraph(
                    "Limits apply per workspace. When a limit is exceeded the API answers "
                    "HTTP 429 with a Retry-After header. Limits reset every 60 seconds."
                ),
            ),
            section(
                "Pagination",
                Paragraph(
                    "List endpoints return 25 items by default and at most 100 items per page."
                ),
            ),
            section(
                "Authentication",
                Paragraph(
                    "Send an API key as a bearer token. Access tokens issued through OAuth "
                    "expire after 60 minutes; refresh tokens expire after 30 days."
                ),
            ),
        ),
        facts=(
            Fact(
                "Rate limits",
                f"How many API requests per minute does the {PLANS[plan]} plan allow for {name}?",
                f"{rates[plan]:,}",
            ),
        ),
    )


def build() -> Iterator[Document]:
    for product in PRODUCTS:
        for index, feature in enumerate(product.features):
            yield howto_create(product, index, feature)
            yield howto_manage(product, index, feature)
            yield faq_feature(product, index, feature)
            yield ts_limit(product, index, feature)
            yield ts_failure(product, index, feature)
        for position, (year, month) in enumerate(RELEASE_MONTHS):
            yield release_note(product, position, year, month)
        yield ref_limits(product)
        yield ref_plans(product)
        yield ref_errors(product)
        yield ref_api(product)
