"""Policies and the general FAQs that restate them.

Twelve policy topics, each published per region. Four topics also keep a
superseded 2025 version, so the corpus contains conflicting facts that only
the ``status`` metadata (or the archive note) can tell apart.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from rag_assistant.corpus.model import (
    Bullets,
    Document,
    Fact,
    Note,
    Paragraph,
    Section,
    Steps,
    Table,
    section,
)
from rag_assistant.corpus.world import (
    COMPANY,
    DOMAIN,
    HELP_URL,
    OLD_BUSINESS_SEV1,
    PLANS,
    REGIONS,
    RESPONSE_TARGETS,
    UPTIME,
    Region,
)

Content = tuple[tuple[Section, ...], tuple[Fact, ...]]
OLD_EFFECTIVE = "2025-03-01"


def _refund(r: Region, old: bool) -> Content:
    days = r.old_refund_days if old else r.refund_days
    processing = r.old_refund_processing_days if old else r.refund_processing_days
    annual = (
        f"Annual plans are refunded in full within the {days} days and not afterwards."
        if old
        else "Annual plans: the unused full months are refunded."
    )
    renewal = (
        "Renewal payments are not refundable."
        if old
        else "Renewal payments can be refunded within 7 days of the renewal date."
    )
    return (
        (
            section(
                "Eligibility",
                Paragraph(
                    f"Customers billed in the {r.name} can request a refund within {days} days "
                    "of the first payment for a new subscription."
                ),
                Bullets(
                    ("Monthly plans: the most recent payment is refunded in full.", annual, renewal)
                ),
            ),
            section(
                "How to request a refund",
                Steps(
                    (
                        "Open **Settings > Billing > Payments**.",
                        "Select the payment and choose **Request refund**.",
                        "Pick a reason and submit the request.",
                    )
                ),
                Paragraph(
                    "Approved refunds are returned to the original payment method within "
                    f"{processing} business days."
                ),
            ),
            section(
                "What is not refundable",
                Bullets(
                    (
                        "Usage-based charges such as extra signature requests.",
                        "Onboarding and training services that were already delivered.",
                        "Payments made more than 12 months ago.",
                    )
                ),
            ),
        ),
        (
            Fact(
                "Eligibility",
                f"Within how many days of the first payment can customers in the {r.name} "
                "request a refund?",
                f"{days} days",
            ),
            Fact(
                "How to request a refund",
                f"How long does an approved refund take to reach the original payment method "
                f"for customers in the {r.name}?",
                f"{processing} business days",
            ),
        ),
    )


def _cancellation(r: Region, old: bool) -> Content:
    return (
        (
            section(
                "Cancelling a subscription",
                Paragraph(
                    "An Owner can cancel at any time from **Settings > Billing > Plan**. "
                    "The workspace stays active until the end of the period already paid for."
                ),
            ),
            section(
                "Automatic renewal",
                Paragraph(
                    f"Subscriptions renew automatically. For customers in the {r.name}, an annual "
                    f"plan must be cancelled at least {r.cancel_notice_days} days before the "
                    "renewal date to avoid the next charge. A monthly plan can be cancelled up "
                    "to 1 day before renewal."
                ),
                Paragraph(
                    "We email the billing contact 45 days and again 7 days before an annual "
                    "renewal."
                ),
            ),
            section(
                "After cancellation",
                Bullets(
                    (
                        "When the paid period ends, the workspace becomes read-only for 30 days.",
                        "An Owner can reactivate the workspace during those 30 days without "
                        "losing data.",
                        "After 30 days the workspace is closed and its data is deleted as "
                        "described in the data retention policy.",
                    )
                ),
            ),
        ),
        (
            Fact(
                "Automatic renewal",
                f"How many days before renewal must an annual plan be cancelled in the {r.name}?",
                f"{r.cancel_notice_days} days",
            ),
        ),
    )


def _retention(r: Region, old: bool) -> Content:
    return (
        (
            section(
                "While a subscription is active",
                Bullets(
                    (
                        "Deleted items stay in the trash for 30 days.",
                        "Backups are kept for 35 days.",
                        "Audit log events are kept for 90 days on the Business plan and "
                        "365 days on the Enterprise plan.",
                    )
                ),
            ),
            section(
                "Deletion requests",
                Paragraph(
                    f"People in the {r.name} can ask us to delete their personal data. We "
                    f"complete a verified request within {r.deletion_request_days} days."
                ),
                Steps(
                    (
                        f"Write to privacy@{DOMAIN} from the address linked to the account.",
                        "Confirm your identity when we reply.",
                        "We confirm by email when the deletion is complete.",
                    )
                ),
            ),
            section(
                "After a workspace is closed",
                Paragraph(
                    "Workspace data is deleted 30 days after closure and is removed from "
                    "backups within a further 35 days."
                ),
            ),
        ),
        (
            Fact(
                "Deletion requests",
                f"Within how many days is a verified personal data deletion request completed "
                f"for people in the {r.name}?",
                f"{r.deletion_request_days} days",
            ),
        ),
    )


def _privacy(r: Region, old: bool) -> Content:
    return (
        (
            section(
                "Where data is stored",
                Paragraph(
                    f"Workspaces created in the {r.name} are stored in the {r.data_region} data "
                    "region by default. Enterprise customers can choose a different region when "
                    "the workspace is created."
                ),
            ),
            section(
                "Subprocessors",
                Paragraph(
                    f"The current list of subprocessors is published at {HELP_URL}/subprocessors. "
                    "We give 30 days notice before adding a new one."
                ),
            ),
            section(
                "Your rights",
                Bullets(
                    (
                        "See the personal data we hold about you.",
                        "Correct data that is wrong.",
                        "Receive a copy of your data in a common file format.",
                        "Ask for your data to be deleted.",
                    )
                ),
                Paragraph(
                    f"Send requests to privacy@{DOMAIN}. We answer within "
                    f"{r.deletion_request_days} days."
                ),
            ),
            section(
                "Cookies",
                Paragraph(
                    "The help center uses essential cookies and one optional analytics cookie "
                    "that expires after 13 months."
                ),
            ),
        ),
        (
            Fact(
                "Where data is stored",
                f"Which data region stores workspaces created in the {r.name} by default?",
                r.data_region,
            ),
        ),
    )


def _sla(r: Region, old: bool) -> Content:
    column = 1 if old else 0
    credits = ("5%", "10%", "25%") if old else ("10%", "25%", "50%")
    claim_days = 15 if old else 30
    notice_days = 3 if old else 5
    return (
        (
            section(
                "Uptime commitment",
                Table(
                    ("Plan", "Monthly uptime commitment"),
                    tuple((PLANS[i], UPTIME[i][column]) for i in range(len(PLANS))),
                ),
            ),
            section(
                "Service credits",
                Table(
                    ("Monthly uptime", "Credit"),
                    (
                        ("Below the commitment but at least 99.0%", credits[0]),
                        ("At least 95.0% but below 99.0%", credits[1]),
                        ("Below 95.0%", credits[2]),
                    ),
                ),
                Paragraph(
                    f"Request a credit within {claim_days} days of the end of the month in "
                    "which the downtime happened. Credits are applied to the next invoice."
                ),
            ),
            section(
                "Planned maintenance",
                Paragraph(
                    f"Planned maintenance for the {r.data_region} data region takes place on "
                    f"{r.maintenance_window} and is announced at least {notice_days} days ahead. "
                    "Planned maintenance does not count as downtime."
                ),
            ),
        ),
        (
            Fact(
                "Uptime commitment",
                f"What monthly uptime does {COMPANY} commit to on the Business plan?",
                UPTIME[2][column],
            ),
            Fact(
                "Service credits",
                "Within how many days must a service credit be requested?",
                f"{claim_days} days",
            ),
            Fact(
                "Planned maintenance",
                f"When does planned maintenance take place for the {r.data_region} data region?",
                r.maintenance_window,
            ),
        ),
    )


def _support(r: Region, old: bool) -> Content:
    targets = [list(row) for row in RESPONSE_TARGETS]
    if old:
        targets[2][0] = OLD_BUSINESS_SEV1
    return (
        (
            section(
                "Support hours",
                Paragraph(
                    f"Support for customers in the {r.name} is available {r.support_hours}. "
                    "Enterprise customers can reach an on-call engineer at any time for "
                    "severity 1 issues."
                ),
            ),
            section(
                "Channels",
                Table(
                    ("Plan", "Channels"),
                    (
                        ("Starter", "Email"),
                        ("Team", "Email and chat"),
                        ("Business", "Email, chat and phone"),
                        ("Enterprise", "Email, chat, phone and a named contact"),
                    ),
                ),
                Paragraph(f"The phone number for the {r.name} is {r.phone}."),
            ),
            section(
                "Severity levels",
                Bullets(
                    (
                        "Severity 1: a product is unavailable or data is at risk.",
                        "Severity 2: an important feature does not work and there is no workaround.",
                        "Severity 3: a question, or a problem with a workaround.",
                    )
                ),
            ),
            section(
                "First response targets",
                Table(
                    ("Plan", "Severity 1", "Severity 2", "Severity 3"),
                    tuple((PLANS[i], *targets[i]) for i in range(len(PLANS))),
                ),
            ),
        ),
        (
            Fact(
                "Support hours",
                f"During which hours is support available for customers in the {r.name}?",
                r.support_hours,
            ),
            Fact(
                "First response targets",
                "What is the first response target for a severity 1 issue on the Business plan?",
                targets[2][0],
            ),
        ),
    )


def _security(r: Region, old: bool) -> Content:
    length = 8 if old else 12
    mfa = (
        "Multi-factor authentication is recommended for Owners and Admins."
        if old
        else "Multi-factor authentication is required for Owners and Admins."
    )
    return (
        (
            section(
                "Accounts and sign-in",
                Bullets(
                    (
                        f"Passwords must be at least {length} characters long.",
                        mfa,
                        "Sessions end after 12 hours. A workspace can set an idle timeout "
                        "from 15 minutes to 8 hours.",
                        "An account is locked for 15 minutes after 5 failed sign-in attempts.",
                    )
                ),
            ),
            section(
                "Data protection",
                Bullets(
                    (
                        "Data is encrypted at rest with AES-256 and in transit with TLS 1.2 "
                        "or later.",
                        "Backups run every hour and are kept for 35 days.",
                        "The recovery point objective is 1 hour and the recovery time "
                        "objective is 4 hours.",
                    )
                ),
            ),
            section(
                "Testing",
                Paragraph(
                    "An independent firm carries out a penetration test every 12 months. "
                    "Critical findings are fixed within 7 days and high findings within 30 days."
                ),
            ),
            section(
                "Incident notification",
                Paragraph(
                    f"If a security incident affects data of a workspace in the {r.name}, we "
                    f"notify the workspace Owner within {r.breach_notice_hours} hours of "
                    "confirming it."
                ),
            ),
            section(
                "Reporting a vulnerability",
                Paragraph(
                    f"Write to security@{DOMAIN}. We acknowledge reports within 2 business days."
                ),
            ),
        ),
        (
            Fact(
                "Accounts and sign-in",
                "What is the minimum password length?",
                f"{length} characters",
            ),
            Fact(
                "Incident notification",
                f"Within how many hours is a workspace Owner in the {r.name} notified of a "
                "confirmed security incident?",
                f"{r.breach_notice_hours} hours",
            ),
        ),
    )


def _acceptable_use(r: Region, old: bool) -> Content:
    return (
        (
            section(
                "Prohibited uses",
                Bullets(
                    (
                        "Sending bulk email to people who did not ask for it.",
                        "Storing or sharing content that is illegal. For workspaces in the "
                        f"{r.name}, this is decided by the law that applies there.",
                        "Trying to access another customer's workspace.",
                        "Reselling the service without a written agreement.",
                    )
                ),
            ),
            section(
                "Fair use",
                Paragraph(
                    "Automated sign-ups and API traffic above 10 times the rate limit of your "
                    "plan are not allowed."
                ),
            ),
            section(
                "Enforcement",
                Paragraph(
                    "We give 48 hours notice before suspending a workspace, unless there is an "
                    f"immediate security risk. An Owner can appeal within 14 days by writing to "
                    f"trust@{DOMAIN}."
                ),
            ),
        ),
        (
            Fact(
                "Enforcement",
                "How much notice is given before a workspace is suspended?",
                "48 hours",
            ),
        ),
    )


def _billing(r: Region, old: bool) -> Content:
    return (
        (
            section(
                "Prices and currency",
                Paragraph(f"Customers in the {r.name} are billed in {r.currency}."),
                Table(
                    ("Plan", "Price per seat per month"),
                    tuple((PLANS[i], f"{r.symbol}{r.prices[i]}") for i in range(len(PLANS))),
                ),
                Paragraph("Annual billing costs 15% less than monthly billing."),
            ),
            section(
                "Invoices",
                Paragraph(
                    "Invoices are issued on the first day of each billing period and are due "
                    f"within {r.invoice_terms_days} days. Unpaid balances accrue a late fee of "
                    f"{r.late_fee_percent} per month."
                ),
            ),
            section(
                "Taxes",
                Paragraph(
                    f"Prices do not include {r.tax}. It is added to the invoice where the law "
                    "requires. Add a tax ID under **Settings > Billing > Tax details**."
                ),
            ),
            section(
                "Failed payments",
                Paragraph(
                    "A failed payment is retried 3 times over 10 days. If it still fails, the "
                    "workspace is restricted to read-only, and it is cancelled after 30 days."
                ),
            ),
        ),
        (
            Fact(
                "Prices and currency",
                f"In which currency are customers in the {r.name} billed?",
                r.currency,
            ),
            Fact(
                "Invoices",
                f"Within how many days are invoices due for customers in the {r.name}?",
                f"{r.invoice_terms_days} days",
            ),
            Fact(
                "Invoices",
                f"What late fee applies to unpaid balances in the {r.name}?",
                f"{r.late_fee_percent} per month",
            ),
        ),
    )


def _trials(r: Region, old: bool) -> Content:
    proof = "a tax-exemption letter" if r.key == "us" else "a registration certificate"
    return (
        (
            section(
                "Free trial",
                Bullets(
                    (
                        "Every product can be tried free for 14 days with the features of the "
                        "Business plan.",
                        "No payment card is needed to start a trial.",
                        "A trial workspace can have up to 5 members.",
                        "A trial can be extended once, by 7 days, on request.",
                    )
                ),
            ),
            section(
                "Discounts",
                Table(
                    ("Who", "Discount"),
                    (
                        ("Schools and universities", "40%"),
                        ("Registered nonprofits", "30%"),
                        ("Companies founded less than 2 years ago", "50% for the first year"),
                    ),
                ),
                Paragraph(
                    f"Discounts apply to list prices in {r.currency} and cannot be combined."
                ),
            ),
            section(
                "Proving eligibility",
                Paragraph(
                    f"Organizations in the {r.name} prove eligibility with {proof}. We review "
                    "documents within 10 business days."
                ),
            ),
        ),
        (
            Fact("Free trial", "How long is the free trial?", "14 days"),
            Fact("Discounts", "What discount do schools and universities receive?", "40%"),
        ),
    )


def _incidents(r: Region, old: bool) -> Content:
    return (
        (
            section(
                "Updates during an incident",
                Table(
                    ("Severity", "First update", "Further updates"),
                    (
                        ("Severity 1", "within 15 minutes", "every 30 minutes"),
                        ("Severity 2", "within 30 minutes", "every 2 hours"),
                        ("Severity 3", "within 4 hours", "once a day"),
                    ),
                ),
            ),
            section(
                "Where we post updates",
                Paragraph(
                    f"Updates appear at {HELP_URL}/status. For incidents in the {r.data_region} "
                    f"data region we also email the Owners and Admins of affected workspaces "
                    f"in the {r.name}."
                ),
            ),
            section(
                "After an incident",
                Paragraph(
                    "For every severity 1 incident we publish a review within 5 business days. "
                    "It explains what happened, the impact and what we changed."
                ),
            ),
        ),
        (
            Fact(
                "Updates during an incident",
                "How often are updates posted during a severity 1 incident?",
                "every 30 minutes",
            ),
            Fact(
                "After an incident",
                "How soon after a severity 1 incident is a review published?",
                "within 5 business days",
            ),
        ),
    )


def _api_lifecycle(r: Region, old: bool) -> Content:
    endpoint = f"https://{r.data_region}.api.{DOMAIN}"
    return (
        (
            section(
                "Versions",
                Paragraph(
                    "The current API version is v2. Version v1 was retired on 2026-06-30 and "
                    "now answers HTTP 410."
                ),
            ),
            section(
                "Deprecation notice",
                Paragraph(
                    "We give at least 12 months notice before retiring an API version or "
                    "removing an endpoint. Notices are emailed to Admins and published in "
                    "the changelog."
                ),
            ),
            section(
                "Regional endpoint",
                Paragraph(
                    f"Integrations for workspaces in the {r.name} should call {endpoint}, "
                    "which keeps requests inside the region."
                ),
            ),
            section(
                "What counts as a breaking change",
                Bullets(
                    (
                        "Removing or renaming a field.",
                        "Changing the type of a field.",
                        "Making an optional parameter required.",
                    )
                ),
                Note("Adding new fields or endpoints is not a breaking change."),
            ),
        ),
        (
            Fact(
                "Deprecation notice",
                "How much notice is given before an API version is retired?",
                "at least 12 months",
            ),
            Fact("Versions", "When was API version v1 retired?", "2026-06-30"),
        ),
    )


@dataclass(frozen=True)
class Topic:
    key: str
    title: str
    effective: str
    build: Callable[[Region, bool], Content]
    regions_with_old_version: tuple[str, ...] = ()


TOPICS: tuple[Topic, ...] = (
    Topic("refund", "Refund policy", "2026-04-01", _refund, ("us", "eu", "uk", "apac")),
    Topic("cancellation", "Cancellation and renewal policy", "2026-01-15", _cancellation),
    Topic("data-retention", "Data retention and deletion policy", "2026-02-01", _retention),
    Topic("privacy", "Privacy and data location policy", "2026-02-01", _privacy),
    Topic("sla", "Service level agreement", "2026-03-01", _sla, ("us", "eu", "uk", "apac")),
    Topic("support", "Support policy", "2026-05-01", _support, ("us", "eu", "uk", "apac")),
    Topic("security", "Security policy", "2026-06-01", _security, ("us", "eu")),
    Topic("acceptable-use", "Acceptable use policy", "2025-11-01", _acceptable_use),
    Topic("billing", "Billing and tax policy", "2026-01-01", _billing),
    Topic("trials", "Trial and discount policy", "2026-01-01", _trials),
    Topic("incidents", "Incident communication policy", "2026-03-15", _incidents),
    Topic("api-lifecycle", "API versioning and deprecation policy", "2025-10-01", _api_lifecycle),
)


def policy(topic: Topic, region: Region, *, old: bool) -> Document:
    sections, facts = topic.build(region, old)
    current_id = f"policy-{topic.key}-{region.key}"
    contact = section(
        "Questions",
        Paragraph(f"Questions about this policy can be sent to policies@{DOMAIN}."),
    )
    if old:
        archived = section(
            "Archived version",
            Note(
                f"This version was replaced on {topic.effective} and is kept for reference "
                "only. It no longer applies."
            ),
        )
        return Document(
            doc_id=f"{current_id}-2025",
            title=f"{topic.title} ({region.name}), 2025 version",
            doc_type="policy",
            product="all",
            region=region.key,
            version="2025.1",
            effective=OLD_EFFECTIVE,
            updated=OLD_EFFECTIVE,
            summary=(
                f"This policy applied to customers in the {region.name} from {OLD_EFFECTIVE} "
                f"until {topic.effective}."
            ),
            sections=(archived, *sections, contact),
            facts=facts,
            status="superseded",
            superseded_by=current_id,
        )
    replaces = (
        f" It replaces the version that took effect on {OLD_EFFECTIVE}."
        if region.key in topic.regions_with_old_version
        else ""
    )
    return Document(
        doc_id=current_id,
        title=f"{topic.title} ({region.name})",
        doc_type="policy",
        product="all",
        region=region.key,
        version="2026.1",
        effective=topic.effective,
        updated=topic.effective,
        summary=(
            f"This policy applies to customers in the {region.name}. It took effect on "
            f"{topic.effective}.{replaces}"
        ),
        sections=(*sections, contact),
        facts=facts,
    )


# --------------------------------------------------------------------------- #
# General FAQs: the same facts as the policies, phrased as questions
# --------------------------------------------------------------------------- #


def _qa(*pairs: tuple[str, str]) -> tuple[Section, ...]:
    return tuple(section(question, Paragraph(answer)) for question, answer in pairs)


def general_faqs(r: Region) -> Iterator[Document]:
    def faq(
        slug: str, title: str, sections: tuple[Section, ...], facts: tuple[Fact, ...]
    ) -> Document:
        return Document(
            doc_id=f"faq-{slug}-{r.key}",
            title=f"{title} ({r.name})",
            doc_type="faq",
            product="all",
            region=r.key,
            version="1",
            effective="2026-06-15",
            updated="2026-06-15",
            summary=f"Common questions from customers in the {r.name}.",
            sections=sections,
            facts=facts,
        )

    q_window = "How long do I have to ask for a refund?"
    yield faq(
        "refunds",
        "Refunds: frequently asked questions",
        _qa(
            (
                q_window,
                f"Customers in the {r.name} can ask within {r.refund_days} days of the first "
                "payment for a new subscription.",
            ),
            (
                "How long does a refund take?",
                f"Approved refunds reach the original payment method within "
                f"{r.refund_processing_days} business days.",
            ),
            (
                "Can I get a refund for a renewal?",
                "Yes, if you ask within 7 days of the renewal date.",
            ),
            (
                "Where do I ask?",
                "Under **Settings > Billing > Payments**, select the payment and choose "
                "**Request refund**.",
            ),
        ),
        (
            Fact(
                q_window,
                f"What is the refund window for a new subscription in the {r.name}?",
                f"{r.refund_days} days",
            ),
        ),
    )

    q_price = "What does each plan cost?"
    prices = ", ".join(f"{PLANS[i]} {r.symbol}{r.prices[i]}" for i in range(len(PLANS)))
    yield faq(
        "billing",
        "Billing: frequently asked questions",
        _qa(
            (q_price, f"Per seat per month in {r.currency}: {prices}."),
            (
                "Is tax included?",
                f"No. {r.tax[0].upper()}{r.tax[1:]} is added where the law requires it.",
            ),
            (
                "When is an invoice due?",
                f"Within {r.invoice_terms_days} days of the invoice date.",
            ),
            (
                "Is annual billing cheaper?",
                "Yes. Annual billing costs 15% less than monthly billing.",
            ),
            (
                "What happens if a payment fails?",
                "We retry 3 times over 10 days. After that the workspace becomes read-only.",
            ),
        ),
        (
            Fact(
                q_price,
                f"What is the monthly price per seat of the Team plan in the {r.name}?",
                f"{r.symbol}{r.prices[1]}",
            ),
        ),
    )

    q_hours = "When is support open?"
    yield faq(
        "support",
        "Getting support: frequently asked questions",
        _qa(
            (q_hours, f"{r.support_hours}."),
            (
                "How do I reach support?",
                "By email on every plan, by chat from the Team plan, and by phone from the "
                f"Business plan. The phone number for the {r.name} is {r.phone}.",
            ),
            (
                "How fast will you answer an urgent problem?",
                f"For a severity 1 issue the first response target is {RESPONSE_TARGETS[2][0]} "
                f"on the Business plan and {RESPONSE_TARGETS[3][0]} on the Enterprise plan.",
            ),
            (
                "Where can I see if there is an outage?",
                f"At {HELP_URL}/status.",
            ),
        ),
        (
            Fact(
                q_hours,
                f"When is support open for customers in the {r.name}?",
                r.support_hours,
            ),
        ),
    )

    q_where = "Where is our data stored?"
    yield faq(
        "data",
        "Your data: frequently asked questions",
        _qa(
            (
                q_where,
                f"Workspaces created in the {r.name} are stored in the {r.data_region} data "
                "region unless an Enterprise customer chose another region.",
            ),
            (
                "How do I ask for my personal data to be deleted?",
                f"Write to privacy@{DOMAIN}. Verified requests are completed within "
                f"{r.deletion_request_days} days.",
            ),
            (
                "How long are backups kept?",
                "For 35 days.",
            ),
            (
                "What happens to our data when we cancel?",
                "The workspace is read-only for 30 days, then it is closed and the data is deleted.",
            ),
        ),
        (
            Fact(
                q_where,
                f"In which data region are {r.name} workspaces stored by default?",
                r.data_region,
            ),
        ),
    )

    q_trial = "How long is the free trial?"
    yield faq(
        "trials",
        "Trials and discounts: frequently asked questions",
        _qa(
            (q_trial, "14 days, with the features of the Business plan. No card is needed."),
            (
                "Can the trial be extended?",
                "Once, by 7 days. Ask support before the trial ends.",
            ),
            (
                "Do you offer discounts?",
                "Schools and universities receive 40%, registered nonprofits 30%, and "
                "companies founded less than 2 years ago 50% for the first year. Discounts "
                f"apply to list prices in {r.currency}.",
            ),
            (
                "How do we cancel before being charged?",
                f"Cancel an annual plan at least {r.cancel_notice_days} days before renewal, "
                "or a monthly plan up to 1 day before.",
            ),
        ),
        (Fact(q_trial, "How many days does the free trial last?", "14 days"),),
    )


def build() -> Iterator[Document]:
    for topic in TOPICS:
        for region in REGIONS:
            yield policy(topic, region, old=False)
            if region.key in topic.regions_with_old_version:
                yield policy(topic, region, old=True)
    for region in REGIONS:
        yield from general_faqs(region)
