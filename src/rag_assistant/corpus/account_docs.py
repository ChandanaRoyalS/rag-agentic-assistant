"""Workspace-level documents that are not tied to one product.

Twenty account how-to articles, twenty general troubleshooting articles, and
ten reference pages (support hours and pricing per region, glossary, roles).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from rag_assistant.corpus.model import (
    Bullets,
    Document,
    Fact,
    Note,
    Paragraph,
    Steps,
    Table,
    iso_date,
    section,
)
from rag_assistant.corpus.world import (
    COMPANY,
    DOMAIN,
    HELP_URL,
    PLANS,
    PRODUCTS,
    REGIONS,
    RESPONSE_TARGETS,
    SUPPORT_EMAIL,
    Region,
)


@dataclass(frozen=True)
class AccountTask:
    key: str
    title: str
    path: str
    role: str
    min_plan: int
    steps: tuple[str, ...]
    detail: str
    question: str
    answer: str


# fmt: off
ACCOUNT_TASKS: tuple[AccountTask, ...] = (
    AccountTask("invite-users", "Invite people to your workspace", "Settings > Members", "Admin", 0,
        ("Select **Invite**.", "Enter one email address per line.", "Choose a role and select **Send invitations**."),
        "Invitations expire after 7 days. You can resend an expired invitation from the same page.",
        "How long is a workspace invitation valid?", "7 days"),
    AccountTask("remove-users", "Remove a member and reassign their work", "Settings > Members", "Admin", 0,
        ("Select the member.", "Choose **Remove from workspace**.", "Pick a member to receive their open items and confirm."),
        "Removed members lose access immediately. Their seat is released at the end of the billing period.",
        "When is a seat released after a member is removed?", "at the end of the billing period"),
    AccountTask("change-plan", "Upgrade or downgrade your plan", "Settings > Billing > Plan", "Owner", 0,
        ("Select **Change plan**.", "Choose the new plan and the number of seats.", "Review the price and select **Confirm**."),
        "Upgrades apply immediately and are prorated. Downgrades apply at the next renewal date. Items over the new plan limits are kept read-only for 30 days.",
        "When does a plan downgrade take effect?", "at the next renewal date"),
    AccountTask("payment-method", "Update your payment method", "Settings > Billing > Payment method", "Billing admin", 0,
        ("Select **Replace card**.", "Enter the new card details.", "Select **Save**. The new card is used for the next charge."),
        "A failed payment is retried 3 times over 10 days before the workspace is restricted.",
        "How many times is a failed payment retried?", "3 times"),
    AccountTask("download-invoices", "Download invoices and receipts", "Settings > Billing > Invoices", "Billing admin", 0,
        ("Choose the billing period.", "Select **Download PDF** next to the invoice.", "To receive invoices by email, add a billing contact under **Billing contacts**."),
        "Invoices stay available for 7 years after they are issued.",
        "For how long are invoices available to download?", "7 years"),
    AccountTask("enable-mfa", "Turn on multi-factor authentication", "Settings > Security > Sign-in", "Admin", 0,
        ("Turn on **Require multi-factor authentication**.", "Choose which roles the rule applies to.", "Select **Save**. Members are asked to enrol at their next sign-in."),
        "Each member receives 10 single-use backup codes when they enrol.",
        "How many backup codes does a member receive when enrolling in multi-factor authentication?", "10"),
    AccountTask("configure-sso", "Set up SAML single sign-on", "Settings > Security > Single sign-on", "Owner", 2,
        ("Select **Add identity provider**.", "Upload the metadata file from your identity provider.", "Test the connection, then turn on **Require SSO**."),
        "Single sign-on is available on the Business plan and higher. Owners can always sign in with a password as a fallback.",
        "Which plan is required for SAML single sign-on?", "Business"),
    AccountTask("scim", "Provision members with SCIM", "Settings > Security > Provisioning", "Owner", 3,
        ("Select **Generate token**.", "Paste the token and the SCIM URL into your identity provider.", "Assign groups in the identity provider and start provisioning."),
        "SCIM provisioning is available on the Enterprise plan. SCIM tokens expire after 365 days.",
        "After how many days does a SCIM token expire?", "365 days"),
    AccountTask("transfer-ownership", "Transfer workspace ownership", "Settings > General > Ownership", "Owner", 0,
        ("Select **Transfer ownership**.", "Choose an existing Admin as the new Owner.", "Confirm with your password."),
        "The new Owner must accept within 72 hours. After the transfer the previous Owner becomes an Admin.",
        "How long does a new Owner have to accept an ownership transfer?", "72 hours"),
    AccountTask("workspace-url", "Change your workspace URL", "Settings > General > Workspace URL", "Owner", 0,
        ("Enter the new address.", "Select **Check availability**.", "Select **Save**."),
        "The old address redirects to the new one for 90 days. The URL can be changed once every 30 days.",
        "For how long does the old workspace URL redirect after a change?", "90 days"),
    AccountTask("export-data", "Export all workspace data", "Settings > General > Export", "Owner", 0,
        ("Select **Start export**.", "Choose the products to include.", "Wait for the email that says the export is ready."),
        "Exports are delivered as a ZIP archive. The download link expires after 48 hours.",
        "After how long does a workspace export download link expire?", "48 hours"),
    AccountTask("delete-workspace", "Delete a workspace", "Settings > General > Delete workspace", "Owner", 0,
        ("Pay any open invoices.", "Select **Delete workspace** and type the workspace name.", "Confirm with your password."),
        "Deletion starts a 30-day grace period during which an Owner can restore the workspace. After that the data is removed and cannot be recovered.",
        "How long is the grace period after a workspace is deleted?", "30-day"),
    AccountTask("api-keys", "Create and rotate API keys", "Settings > Developers > API keys", "Admin", 0,
        ("Select **Create key** and name it.", "Copy the key now. It is shown only once.", "To rotate, create a new key, update your integration, then revoke the old key."),
        "A workspace can have up to 10 active API keys. Keys expire after 90 days unless they are rotated.",
        "How many active API keys can a workspace have?", "10"),
    AccountTask("audit-log", "Review the audit log", "Settings > Security > Audit log", "Admin", 2,
        ("Choose a date range.", "Filter by member, product or action.", "Select **Export CSV** to download the result."),
        "The audit log is available on the Business plan and higher. Events are kept for 90 days on Business and 365 days on Enterprise.",
        "For how long are audit log events kept on the Enterprise plan?", "365 days"),
    AccountTask("data-region", "Choose where your data is stored", "Settings > General > Data region", "Owner", 3,
        ("Open the **Data region** panel to see the current region.", "Select **Request a move** and choose the target region.", "Schedule the move with the support team."),
        "The data region is chosen when a workspace is created. Moving an existing workspace is available on the Enterprise plan and takes up to 10 business days.",
        "How long does moving a workspace to another data region take?", "10 business days"),
    AccountTask("notifications", "Manage email and in-app notifications", "Profile > Notifications", "Member", 0,
        ("Choose the events you want to hear about.", "Pick email, in-app or both for each event.", "Select **Save**."),
        "The daily digest email is sent at 08:00 in your profile time zone.",
        "At what time is the daily digest email sent?", "08:00"),
    AccountTask("custom-domain", "Use a custom domain for your help center", "Settings > Help center > Domain", "Admin", 1,
        ("Enter the domain, for example help.yourcompany.example.", "Add the CNAME record shown on screen at your DNS provider.", "Select **Verify**."),
        "Custom domains are available on the Team plan and higher. DNS changes can take up to 48 hours to be detected. Certificates renew automatically every 60 days.",
        "How often do custom domain certificates renew?", "every 60 days"),
    AccountTask("ip-allowlist", "Restrict access by IP address", "Settings > Security > Network", "Owner", 3,
        ("Turn on **IP allowlist**.", "Add each range in CIDR notation.", "Select **Save**. Your own address must be in the list."),
        "IP allowlists are available on the Enterprise plan. You can add up to 50 IP ranges.",
        "How many IP ranges can an allowlist contain?", "50"),
    AccountTask("session-timeout", "Set the session timeout", "Settings > Security > Sessions", "Admin", 2,
        ("Choose an idle timeout.", "Decide whether mobile apps follow the same rule.", "Select **Save**."),
        "Available on the Business plan and higher. The idle timeout can be set from 15 minutes to 8 hours. The default is 2 hours.",
        "What is the default idle session timeout?", "2 hours"),
    AccountTask("guest-access", "Give guests limited access", "Settings > Members > Guests", "Admin", 1,
        ("Select **Invite guest**.", "Choose the folders, inboxes or dashboards the guest may see.", "Set an end date and send the invitation."),
        "Guests are available on the Team plan and higher. Up to 5 guests per paid seat are free. Guest access ends after 30 days unless it is renewed.",
        "How many guests per paid seat are free?", "5"),
)
# fmt: on


@dataclass(frozen=True)
class Problem:
    key: str
    title: str
    symptom: str
    cause: str
    steps: tuple[str, ...]
    question: str
    answer: str


# fmt: off
PROBLEMS: tuple[Problem, ...] = (
    Problem("login-locked", "Account locked after failed sign-in attempts",
        "The sign-in page says the account is temporarily locked.",
        "After 5 failed sign-in attempts an account is locked for 15 minutes.",
        ("Wait 15 minutes.", "Sign in again, or select **Forgot password** to set a new password.", "If the lock returns, ask an Admin to check **Settings > Security > Sign-in** for unusual activity."),
        "For how long is an account locked after too many failed sign-in attempts?", "15 minutes"),
    Problem("reset-link-expired", "Password reset link has expired",
        "Opening the link in the reset email shows a message that the link is no longer valid.",
        "Reset links expire after 60 minutes and can be used only once.",
        ("Open the sign-in page and select **Forgot password** again.", "Use the newest email. Older links stop working when a new one is sent.", "Check the spam folder if the email does not arrive within 5 minutes."),
        "After how many minutes does a password reset link expire?", "60 minutes"),
    Problem("mfa-code-rejected", "Authentication code is rejected",
        "A six-digit code from your authenticator app is refused.",
        "Codes are valid for 30 seconds. They are refused when the clock on your phone is wrong by more than 60 seconds.",
        ("Turn on automatic date and time on your phone.", "Wait for the next code and enter it straight away.", "Use one of your backup codes if the problem remains."),
        "For how long is a multi-factor authentication code valid?", "30 seconds"),
    Problem("sso-error", "Single sign-on fails with a SAML error",
        "After signing in at your identity provider you are returned to an error page.",
        "The SAML response was rejected. The usual reasons are an expired certificate or a clock difference of more than 5 minutes between the two systems.",
        ("Check the certificate expiry date in your identity provider.", "Upload the new metadata under **Settings > Security > Single sign-on**.", "Make sure the identity provider clock is synchronized."),
        "What clock difference causes a SAML response to be rejected?", "more than 5 minutes"),
    Problem("email-not-delivered", "Emails sent from your workspace are not delivered",
        "Customers say they did not receive replies or notifications.",
        "Your sending domain is not verified, or the address bounced earlier. Bounced addresses are suppressed for 7 days.",
        ("Open **Settings > Email > Sending domain** and check that SPF and DKIM show as verified.", "Allow up to 48 hours for new DNS records to be detected.", "Remove the address from **Settings > Email > Suppressions**."),
        "For how long is a bounced email address suppressed?", "7 days"),
    Problem("invoice-not-received", "Invoice email did not arrive",
        "A payment was taken but no invoice was emailed.",
        "Invoices are emailed to the billing contact within 24 hours of a payment. They are not sent to the workspace Owner unless the Owner is also a billing contact.",
        ("Check who is listed under **Settings > Billing > Billing contacts**.", "Download the invoice from **Settings > Billing > Invoices**.", "Add the missing address as a billing contact."),
        "How soon after a payment is the invoice emailed?", "within 24 hours"),
    Problem("card-declined", "Card payment was declined",
        "The billing page shows a failed payment and a warning banner.",
        "The card issuer refused the charge. A failed payment is retried 3 times over 10 days.",
        ("Ask your bank whether it blocked the charge.", "Replace the card under **Settings > Billing > Payment method**.", "Select **Retry payment** to charge the new card immediately."),
        "Over how many days is a failed card payment retried?", "10 days"),
    Problem("dashboard-slow", "Dashboards load slowly",
        "A dashboard takes more than a few seconds to appear.",
        "Dashboards with more than 20 widgets, or with a date range above 12 months, need longer to load. Results are cached for 15 minutes.",
        ("Split the dashboard into two smaller dashboards.", "Shorten the default date range.", "Open the dashboard again after the first load to use the cache."),
        "For how long are dashboard results cached?", "15 minutes"),
    Problem("mobile-sync", "Mobile app shows out-of-date information",
        "Changes made on the web do not appear in the mobile app.",
        "The mobile app syncs every 5 minutes on Wi-Fi and every 15 minutes on mobile data. Changes made offline are kept on the device for 14 days.",
        ("Pull down on the list to sync now.", "Check that background refresh is allowed for the app.", "Sign out and in again if the list is still old."),
        "How often does the mobile app sync on Wi-Fi?", "every 5 minutes"),
    Problem("browser-support", "Pages do not display correctly in the browser",
        "Buttons are missing or pages stay blank.",
        f"{COMPANY} supports the latest 2 versions of Chrome, Firefox, Safari and Edge. Older browsers are not tested.",
        ("Update the browser.", "Turn off extensions that block scripts, then reload.", "Try a private window to rule out cached files."),
        f"Which browser versions does {COMPANY} support?", "the latest 2 versions"),
    Problem("api-429", "API requests fail with HTTP 429",
        "An integration stops working and its log shows Too Many Requests.",
        "The workspace sent more API requests than its plan allows. Limits reset every 60 seconds.",
        ("Wait the number of seconds given in the Retry-After header.", "Spread requests out or batch them.", "Check the rate limit for your plan in the API reference."),
        "How often do API rate limits reset?", "every 60 seconds"),
    Problem("webhook-failed", "Webhook deliveries are failing",
        "The receiving system stops getting events.",
        "Your endpoint did not answer within 10 seconds or returned an error. A delivery is retried 5 times over 24 hours. A webhook is turned off after 3 days of failures in a row.",
        ("Check that the endpoint answers with a 2xx status within 10 seconds.", "Open the webhook and select **Redeliver** for failed events.", "Turn the webhook back on after the endpoint is fixed."),
        "How many times is a failed webhook delivery retried?", "5 times"),
    Problem("export-stuck", "A data export does not finish",
        "An export stays in progress for a long time.",
        "Exports larger than 5 GB are split into several files and take longer. A job is cancelled automatically after 6 hours.",
        ("Export one product at a time.", "Choose a shorter date range.", "Start the export again if it was cancelled."),
        "After how many hours is a running export cancelled?", "6 hours"),
    Problem("csv-import", "CSV import is rejected",
        "Uploading a CSV file ends with an error before any rows are imported.",
        "The file is too large or not encoded as UTF-8. Imports accept files up to 25 MB with at most 10,000 rows.",
        ("Save the file as CSV UTF-8.", "Split files with more than 10,000 rows.", "Remove empty columns and try again."),
        "What is the maximum number of rows in a CSV import?", "10,000 rows"),
    Problem("timezone-wrong", "Reports show the wrong time",
        "Times in a report are several hours off.",
        "Reports use the workspace time zone, not the time zone in your profile. Scheduled reports are sent in the workspace time zone as well.",
        ("Check **Settings > General > Time zone**.", "Change the workspace time zone if it is wrong.", "Re-run the report."),
        "Which time zone do reports use?", "the workspace time zone"),
    Problem("notifications-missing", "Notifications are missing",
        "You expected an email or in-app notification that never came.",
        "Email notifications are limited to 20 per hour for each member, and in-app notifications are kept for 30 days.",
        ("Check **Profile > Notifications** for the event type.", "Look in the daily digest, where throttled emails are summarized.", "Add the sending address to your contacts."),
        "How many email notifications can a member receive per hour?", "20 per hour"),
    Problem("seat-count", "Seat count on the invoice looks wrong",
        "The invoice lists more seats than you have active members.",
        "Seat counts update within 1 hour of a change. Deactivated members keep their seat until the end of the billing period.",
        ("Compare **Settings > Members** with **Settings > Billing > Plan**.", "Remove members who should not have a seat.", "Expect the lower count on the next invoice."),
        "How quickly does the seat count update after a change?", "within 1 hour"),
    Problem("cannot-delete-workspace", "Delete workspace button is unavailable",
        "The button to delete the workspace is greyed out.",
        "Only the Owner can delete a workspace, and every open invoice must be paid first. Workspaces under a legal hold cannot be deleted.",
        ("Sign in as the Owner.", "Pay open invoices under **Settings > Billing > Invoices**.", "Release any legal holds, then try again."),
        "Who can delete a workspace?", "Only the Owner"),
    Problem("file-upload-fails", "File upload fails",
        "An upload stops with an error near the end.",
        "The file is larger than the plan allows: 2 GB on Starter and Team, 10 GB on Business and 50 GB on Enterprise.",
        ("Check the size of the file.", "Compress it or split it into parts.", "Upgrade the plan if you regularly need larger files."),
        "What is the largest file that can be uploaded on the Business plan?", "10 GB"),
    Problem("search-missing", "New items do not appear in search",
        "A ticket, file or invoice you just created cannot be found by search.",
        "New content becomes searchable within 10 minutes. A full reindex after a large import can take up to 2 hours.",
        ("Wait 10 minutes and search again.", "Search for an exact phrase in quotes.", "Ask an Admin to check **Settings > General > Search** for a running reindex."),
        "How long until new content is searchable?", "within 10 minutes"),
)
# fmt: on


def account_howto(task: AccountTask) -> Document:
    plan_line = (
        "Available on every plan."
        if task.min_plan == 0
        else f"Requires the {PLANS[task.min_plan]} plan"
        + (" or higher." if task.min_plan < len(PLANS) - 1 else ".")
    )
    return Document(
        doc_id=f"howto-account-{task.key}",
        title=task.title,
        doc_type="how-to",
        product="account",
        region="global",
        version="1",
        effective=iso_date(2026, "account", task.key),
        updated=iso_date(2026, "account", task.key),
        summary=f"How to {task.title[0].lower()}{task.title[1:]} in {COMPANY}.",
        sections=(
            section(
                "Before you begin",
                Bullets((plan_line, f"You need the {task.role} role.")),
            ),
            section("Steps", Steps((f"Open **{task.path}**.", *task.steps))),
            section("Good to know", Paragraph(task.detail)),
            section(
                "Need help?",
                Paragraph(f"Write to {SUPPORT_EMAIL} or start a chat from the help menu."),
            ),
        ),
        facts=(Fact("Good to know", task.question, task.answer),),
    )


def general_troubleshooting(problem: Problem) -> Document:
    return Document(
        doc_id=f"ts-general-{problem.key}",
        title=problem.title,
        doc_type="troubleshooting",
        product="account",
        region="global",
        version="1",
        effective=iso_date(2026, "problem", problem.key),
        updated=iso_date(2026, "problem", problem.key),
        summary=problem.symptom,
        sections=(
            section("Symptoms", Paragraph(problem.symptom)),
            section("Cause", Paragraph(problem.cause)),
            section("Resolution", Steps(problem.steps)),
            section(
                "If the problem continues",
                Paragraph(
                    f"Contact support at {SUPPORT_EMAIL} with your workspace URL and a "
                    "description of what you tried."
                ),
            ),
        ),
        facts=(Fact("Cause", problem.question, problem.answer),),
    )


def ref_support_hours(region: Region) -> Document:
    rows = tuple((PLANS[i], *RESPONSE_TARGETS[i]) for i in range(len(PLANS)))
    return Document(
        doc_id=f"ref-support-hours-{region.key}",
        title=f"Support hours and contact details ({region.name})",
        doc_type="reference",
        product="all",
        region=region.key,
        version="1",
        effective="2026-05-01",
        updated="2026-05-01",
        summary=f"When and how customers in the {region.name} can reach {COMPANY} support.",
        sections=(
            section(
                "Hours",
                Paragraph(
                    f"Support for the {region.name} is open {region.support_hours}. "
                    "Support is closed on public holidays observed in the region. Severity 1 "
                    "cover for Enterprise customers continues at all times."
                ),
            ),
            section(
                "Contact",
                Bullets(
                    (
                        f"Email: {SUPPORT_EMAIL}",
                        "Chat: the help menu inside any product (Team plan and higher)",
                        f"Phone: {region.phone} (Business plan and higher)",
                        f"Service status: {HELP_URL}/status",
                    )
                ),
            ),
            section(
                "First response targets",
                Table(("Plan", "Severity 1", "Severity 2", "Severity 3"), rows),
            ),
        ),
        facts=(
            Fact(
                "Hours",
                f"What are the support hours for customers in the {region.name}?",
                region.support_hours,
            ),
        ),
    )


def ref_pricing(region: Region) -> Document:
    s = region.symbol
    rows = tuple(
        (PLANS[i], f"{s}{region.prices[i]}", f"{s}{round(region.prices[i] * 12 * 0.85)}")
        for i in range(len(PLANS))
    )
    storage = round(region.prices[0] * 0.5)
    return Document(
        doc_id=f"ref-pricing-{region.key}",
        title=f"Pricing ({region.name})",
        doc_type="reference",
        product="all",
        region=region.key,
        version="2026",
        effective="2026-01-01",
        updated="2026-01-01",
        summary=f"List prices in {region.currency} for customers in the {region.name}.",
        sections=(
            section(
                "Plans",
                Table(("Plan", "Per seat per month", "Per seat per year"), rows),
                Paragraph(
                    f"Prices are in {region.currency} and exclude {region.tax}. Annual billing "
                    "costs 15% less than twelve monthly payments. Each plan includes every "
                    "product: " + ", ".join(p.name for p in PRODUCTS) + "."
                ),
            ),
            section(
                "Add-ons",
                Bullets(
                    (
                        f"Extra storage: {s}{storage} per 100 GB per month.",
                        f"Extra signature requests: {s}{region.prices[1]} per pack of 50.",
                        "Guests: free up to 5 per paid seat.",
                    )
                ),
            ),
        ),
        facts=(
            Fact(
                "Plans",
                f"What is the monthly price per seat of the Business plan in the {region.name}?",
                f"{s}{region.prices[2]}",
            ),
        ),
    )


def ref_roles() -> Document:
    return Document(
        doc_id="ref-roles",
        title="Roles and permissions",
        doc_type="reference",
        product="all",
        region="global",
        version="1",
        effective="2026-02-10",
        updated="2026-02-10",
        summary=f"What each workspace role can do in {COMPANY}.",
        sections=(
            section(
                "Roles",
                Table(
                    ("Role", "Can do", "Counts as a paid seat"),
                    (
                        (
                            "Owner",
                            "Everything, including billing and deleting the workspace",
                            "Yes",
                        ),
                        ("Admin", "Manage members, settings and every product", "Yes"),
                        (
                            "Billing admin",
                            "Manage payment details, invoices and Pay settings",
                            "Yes",
                        ),
                        ("Agent", "Work on tickets and manage personal Desk items", "Yes"),
                        ("Member", "Use the products and manage their own items", "Yes"),
                        ("Guest", "See only the items shared with them", "No"),
                    ),
                ),
            ),
            section(
                "Rules",
                Bullets(
                    (
                        "A workspace has exactly one Owner.",
                        "Role changes can take up to 15 minutes to apply everywhere.",
                        "Higher roles include everything lower roles can do, except that a "
                        "Billing admin cannot manage members.",
                    )
                ),
            ),
        ),
        facts=(Fact("Rules", "How many Owners can a workspace have?", "exactly one"),),
    )


def ref_glossary() -> Document:
    terms = (
        ("Workspace", "The account shared by your organization. Plans and limits apply to it."),
        ("Seat", "A paid place for one member. Guests do not use a seat."),
        ("Data region", "The group of data centers where a workspace is stored."),
        ("Severity", "How urgent a support request is, from 1 (most urgent) to 3."),
        ("Billing period", "The month or year covered by one payment."),
        ("Grace period", "Time during which a deleted or downgraded item can still be recovered."),
        ("Recipe", "An automation in Flow: one trigger followed by actions."),
        ("Space", "A top-level area in Vault that holds folders and files."),
    )
    return Document(
        doc_id="ref-glossary",
        title=f"{COMPANY} glossary",
        doc_type="reference",
        product="all",
        region="global",
        version="1",
        effective="2026-01-20",
        updated="2026-01-20",
        summary=f"Short definitions of terms used across the {COMPANY} help center.",
        sections=(
            section("Terms", Table(("Term", "Meaning"), terms)),
            section(
                "More help",
                Note(f"Cannot find a term? Write to docs@{DOMAIN}."),
            ),
        ),
    )


def build() -> Iterator[Document]:
    for task in ACCOUNT_TASKS:
        yield account_howto(task)
    for problem in PROBLEMS:
        yield general_troubleshooting(problem)
    for region in REGIONS:
        yield ref_support_hours(region)
        yield ref_pricing(region)
    yield ref_roles()
    yield ref_glossary()
