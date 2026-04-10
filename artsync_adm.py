# =============================================================================
# CV1014 Mini Project — ArtSync ADM (Streamlit Version)
# =============================================================================
# HOW TO RUN:
#   1. pip install streamlit
#   2. streamlit run artsync_adm.py
# =============================================================================

import sqlite3
import streamlit as st
import pandas as pd

# The database file is stored locally alongside this script
DB_FILE = "adm_events_v7.db"


# =============================================================================
# SECTION 1 — ALGORITHMS  (CT Concept: Algorithm Design)
# =============================================================================
# These two functions are kept exactly as written in the original code.
# They demonstrate custom O(n log n) sorting and fuzzy text matching,
# intentionally avoiding Python built-ins like sorted() or difflib.

def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Calculates the minimum edit distance between two strings.
    Used to implement typo-tolerant ("fuzzy") search.

    CT Concept: Algorithm Design — dynamic programming approach.
    Time Complexity: O(m × n) where m, n are the string lengths.

    Args:
        s1: First string (compared case-insensitively).
        s2: Second string (compared case-insensitively).

    Returns:
        Integer edit distance. Lower = more similar.
    """
    s1 = s1.lower()
    s2 = s2.lower()

    # Ensure s1 is the longer string to keep the inner loop consistent
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    # Use a rolling single-row DP array instead of a full 2-D matrix
    prev = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            insertions    = prev[j + 1] + 1
            deletions     = curr[j]     + 1
            substitutions = prev[j]     + (c1 != c2)
            curr.append(min(insertions, deletions, substitutions))
        prev = curr

    return prev[-1]


def merge_sort_events(events: list, sort_idx: int = 5) -> list:
    """
    Recursively sorts a list of event tuples using Merge Sort.

    CT Concept: Algorithm Design — divide-and-conquer, O(n log n).
    The default sort_idx=5 corresponds to the 'price' column in the
    SQL result tuple: (id, name, date, venue, directions, price, ...).

    Args:
        events:   List of event tuples fetched from the database.
        sort_idx: Tuple index to sort by (default 5 = price).

    Returns:
        A new sorted list (original list is not mutated).
    """
    # Base case: a list of 0 or 1 items is already sorted
    if len(events) <= 1:
        return events

    # Divide: split the list into two halves
    mid   = len(events) // 2
    left  = merge_sort_events(events[:mid],  sort_idx)
    right = merge_sort_events(events[mid:],  sort_idx)

    # Conquer: merge the two sorted halves
    return _merge(left, right, sort_idx)


def _merge(left: list, right: list, idx: int) -> list:
    """
    Helper for merge_sort_events — merges two sorted lists into one.

    Args:
        left, right: Two sorted sublists of event tuples.
        idx:         Tuple index used for comparison.

    Returns:
        Single merged, sorted list.
    """
    result = []
    i = j  = 0

    while i < len(left) and j < len(right):
        if left[i][idx] <= right[j][idx]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    # Append any remaining elements from either half
    result.extend(left[i:])
    result.extend(right[j:])
    return result


# =============================================================================
# SECTION 2 — PATTERN RECOGNITION  (CT Concept: Decorators / Pattern)
# =============================================================================
# The @db_transaction decorator abstracts the repetitive
# connect → execute → commit → close boilerplate away from every
# function that touches the database.  This is the same design
# pattern as the original code, adapted so it works without the
# ipywidgets Output context manager.

def db_transaction(func):
    """
    Decorator that wraps any function with a full SQLite transaction.

    CT Concept: Pattern Recognition — the open/commit/close pattern
    appears in every DB call; the decorator extracts it once.

    Usage:
        @db_transaction
        def my_func(cursor, arg1, arg2): ...
        my_func(arg1, arg2)   # cursor is injected automatically

    The decorator opens a connection, creates a cursor, passes it as
    the first argument to the wrapped function, commits on success,
    and always closes the connection (even on exceptions).
    """
    def wrapper(*args, **kwargs):
        conn   = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        try:
            result = func(cursor, *args, **kwargs)
            conn.commit()
            return result
        finally:
            # The 'finally' block guarantees the connection is closed
            # regardless of whether an exception was raised
            conn.close()
    return wrapper


# =============================================================================
# SECTION 3 — DATABASE SETUP  (CT Concept: System Complexity / Abstraction)
# =============================================================================
# The setup_database function is called once on app start via
# st.cache_resource so Streamlit does not recreate tables on every rerun.

@st.cache_resource          # Run only once per Streamlit server session
def setup_database():
    """
    Creates the three relational tables (events, bookings, reviews)
    and seeds them with sample data if the database is empty.

    CT Concept: System Complexity — three tables with FOREIGN KEY
    relationships and LEFT JOIN aggregations in the query layer.
    """
    conn   = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    # --- Table 1: events ---------------------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS events (
            event_id          INTEGER PRIMARY KEY AUTOINCREMENT,
            event_name        TEXT    NOT NULL,
            event_date        TEXT    NOT NULL,
            venue             TEXT    NOT NULL,
            directions        TEXT    NOT NULL,
            price             REAL    NOT NULL,
            total_tickets     INTEGER NOT NULL,
            available_tickets INTEGER NOT NULL
        )
    """)

    # --- Table 2: bookings (FK → events) ------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS bookings (
            booking_id     INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name   TEXT    NOT NULL,
            email          TEXT    NOT NULL,
            event_id       INTEGER NOT NULL,
            tickets_booked INTEGER NOT NULL,
            FOREIGN KEY (event_id) REFERENCES events(event_id)
        )
    """)

    # --- Table 3: reviews (FK → events) -------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            review_id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id  INTEGER NOT NULL,
            rating    INTEGER NOT NULL,
            comment   TEXT,
            FOREIGN KEY (event_id) REFERENCES events(event_id)
        )
    """)

    # Seed data — only inserted when the database is brand-new (empty)
    cursor.execute("SELECT COUNT(*) FROM events")
    if cursor.fetchone()[0] == 0:
        adm_events = [
            ("Graduation Art Exhibition", "2026-05-15", "ADM Gallery",        "Level 1",        0.00, 150, 150),
            ("Animation Guest Lecture",   "2026-05-20", "ADM Auditorium",     "Level B1",      15.50, 200, 200),
            ("Portfolio Review",          "2026-05-25", "ADM Library",        "Level 1",        0.00,  50,  50),
            ("Foley & Sound Design",      "2026-06-02", "Sound Studio (2-01)","Level 2",       35.00,  20,  20),
            ("Lighting Masterclass",      "2026-06-10", "Photo Studio (2-05)","Level 2",       25.00,  30,  30),
        ]
        cursor.executemany("""
            INSERT INTO events
                (event_name, event_date, venue, directions, price, total_tickets, available_tickets)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, adm_events)

        # Seed a handful of reviews so the rating feature is visible immediately
        dummy_reviews = [
            (1, 5, "Absolutely loved the artwork! Great setup."),
            (1, 4, "Nice exhibition but a bit crowded near the entrance."),
            (2, 5, "Very insightful guest lecture. Learned a lot!"),
            (4, 3, "Good equipment, but the session felt rushed."),
        ]
        cursor.executemany(
            "INSERT INTO reviews (event_id, rating, comment) VALUES (?, ?, ?)",
            dummy_reviews
        )

    conn.commit()
    conn.close()


# =============================================================================
# SECTION 4 — DATA ACCESS LAYER  (CT Concept: Decomposition / Abstraction)
# =============================================================================
# Each function below is a single, focused unit of work (decomposition).
# The @db_transaction decorator hides connection management (abstraction).

@db_transaction
def fetch_all_events(cursor) -> list:
    """
    Retrieves every event together with its aggregated rating data.

    Uses a SQL LEFT JOIN so events without any reviews still appear,
    with IFNULL defaulting their avg rating to 0.

    Returns:
        List of tuples:
        (event_id, event_name, event_date, venue, directions,
         price, total_tickets, available_tickets, avg_rating, review_count)
    """
    cursor.execute("""
        SELECT
            e.event_id,
            e.event_name,
            e.event_date,
            e.venue,
            e.directions,
            e.price,
            e.total_tickets,
            e.available_tickets,
            IFNULL(AVG(r.rating), 0)  AS avg_rating,
            COUNT(r.review_id)        AS review_count
        FROM events e
        LEFT JOIN reviews r ON e.event_id = r.event_id
        GROUP BY e.event_id
    """)
    return cursor.fetchall()


@db_transaction
def fetch_reviews_dict(cursor) -> dict:
    """
    Loads all reviews into a dictionary keyed by event_id.

    Returns:
        { event_id: [(rating, comment), ...], ... }
    """
    cursor.execute("SELECT event_id, rating, comment FROM reviews")
    reviews = {}
    for row in cursor.fetchall():
        eid, rating, comment = row
        reviews.setdefault(eid, []).append((rating, comment))
    return reviews


@db_transaction
def fetch_available_events(cursor) -> list:
    """
    Returns only events that still have tickets left (for the booking page).

    Returns:
        List of (event_id, event_name, price) tuples.
    """
    cursor.execute(
        "SELECT event_id, event_name, price FROM events WHERE available_tickets > 0"
    )
    return cursor.fetchall()


@db_transaction
def fetch_all_event_names(cursor) -> list:
    """
    Returns (event_id, event_name) for every event (used in the review form).
    """
    cursor.execute("SELECT event_id, event_name FROM events")
    return cursor.fetchall()


@db_transaction
def fetch_admin_stats(cursor) -> list:
    """
    Retrieves per-event sales stats for the admin dashboard.

    Uses a LEFT JOIN so events with zero bookings still appear,
    with IFNULL ensuring 0 rather than NULL for the sold count.

    Returns:
        List of (event_name, total_tickets, available_tickets, tickets_sold)
    """
    cursor.execute("""
        SELECT
            e.event_name,
            e.total_tickets,
            e.available_tickets,
            IFNULL(SUM(b.tickets_booked), 0) AS tickets_sold
        FROM events e
        LEFT JOIN bookings b ON e.event_id = b.event_id
        GROUP BY e.event_id
    """)
    return cursor.fetchall()


@db_transaction
def process_booking(cursor, name: str, email: str, event_id: int, qty: int) -> tuple[bool, str]:
    """
    Validates input and, if valid, inserts a booking record and
    decrements the available_tickets count atomically within one
    @db_transaction-managed connection.

    CT Concept: Decomposition — all booking logic lives here, not
    scattered across the UI layer.

    Args:
        name:     Student's full name.
        email:    Student's NTU email address.
        event_id: PK of the chosen event.
        qty:      Number of tickets requested.

    Returns:
        (success: bool, message: str)
    """
    # --- Validation 1: required fields must not be blank -------------------
    if not name.strip() or not email.strip():
        return False, "Please enter both your name and email."

    # --- Validation 2: NTU email format check ------------------------------
    # CT Concept: Algorithm Design — pattern-based string validation
    if not email.strip().endswith("@e.ntu.edu.sg"):
        return False, "❌ Invalid email. Must end with @e.ntu.edu.sg."

    # --- Validation 3: sufficient tickets available -----------------------
    cursor.execute(
        "SELECT available_tickets, event_name, price FROM events WHERE event_id = ?",
        (event_id,)
    )
    result = cursor.fetchone()

    if not result:
        return False, "Event not found."

    available, event_name, price = result

    if available < qty:
        return False, f"❌ Only {available} ticket(s) remaining for '{event_name}'."

    # --- Commit the booking -------------------------------------------------
    total_cost = price * qty
    cursor.execute(
        "UPDATE events SET available_tickets = available_tickets - ? WHERE event_id = ?",
        (qty, event_id)
    )
    cursor.execute(
        "INSERT INTO bookings (student_name, email, event_id, tickets_booked) VALUES (?, ?, ?, ?)",
        (name.strip(), email.strip(), event_id, qty)
    )
    return (
        True,
        f"✅ Booked {qty} ticket(s) for '{event_name}'. "
        f"Total: ${total_cost:.2f}. Confirmation sent to {email.strip()}."
    )


@db_transaction
def post_review(cursor, event_id: int, email: str, rating: int, comment: str) -> tuple[bool, str]:
    """
    Verifies that the reviewer actually booked the event, then
    inserts the review.  Unverified reviewers are rejected.

    Args:
        event_id: FK reference to the event being reviewed.
        email:    Reviewer's NTU email (used to look up their booking).
        rating:   Integer 1–5.
        comment:  Free-text comment (may be empty).

    Returns:
        (success: bool, message: str)
    """
    # --- Validation: NTU email format --------------------------------------
    if not email.strip().endswith("@e.ntu.edu.sg"):
        return False, "❌ Invalid email. Must end with @e.ntu.edu.sg."

    # --- Cross-table verification via FOREIGN KEY relationship -------------
    # The reviews table links to bookings through the shared email + event_id
    cursor.execute(
        "SELECT * FROM bookings WHERE email = ? AND event_id = ?",
        (email.strip(), event_id)
    )
    if not cursor.fetchone():
        return False, f"❌ No booking found for '{email.strip()}' on this event. You must have booked to review."

    cursor.execute(
        "INSERT INTO reviews (event_id, rating, comment) VALUES (?, ?, ?)",
        (event_id, rating, comment)
    )
    return True, "✅ Review posted! Thank you."


@db_transaction
def increase_capacity(cursor, event_id: int, additional_seats: int):
    """
    Admin-only: increases total and available ticket counts for an event.

    Args:
        event_id:         PK of the event to update.
        additional_seats: How many seats to add.
    """
    cursor.execute(
        """
        UPDATE events
        SET total_tickets     = total_tickets     + ?,
            available_tickets = available_tickets + ?
        WHERE event_id = ?
        """,
        (additional_seats, additional_seats, event_id)
    )


# =============================================================================
# SECTION 5 — STREAMLIT UI  (CT Concept: Decomposition — UI separate from logic)
# =============================================================================
# Each page is its own function.  The sidebar simply calls the right one.
# NO database or algorithm code lives inside these functions — they only
# present data and collect user input.

def page_view_events():
    """
    Renders the 'View Events' page.

    Fetches all events, applies the custom merge_sort_events algorithm,
    and displays the result in a styled st.dataframe with per-event
    metric cards underneath for quick scanning.
    """
    st.header("📅 ADM Event Directory")
    st.caption("Events are sorted by price (lowest first) using a custom Merge Sort algorithm.")

    # 1. Fetch raw data from the database
    raw_events = fetch_all_events()

    # 2. Sort using our custom O(n log n) Merge Sort (sort_idx=5 → price column)
    sorted_events = merge_sort_events(raw_events, sort_idx=5)

    if not sorted_events:
        st.warning("No events found in the database.")
        return

    # 3. Build a DataFrame for clean table rendering
    rows = []
    for e in sorted_events:
        event_id, name, date, venue, directions, price, total, available, avg_rating, review_count = e

        # Format rating cell
        if review_count > 0:
            rating_str = f"⭐ {avg_rating:.1f}/5 ({review_count} reviews)"
        else:
            rating_str = "⭐ No reviews yet"

        price_str = "Free" if price == 0.00 else f"${price:.2f}"

        rows.append({
            "ID":        event_id,
            "Event":     name,
            "Date":      date,
            "Venue":     f"{venue} ({directions})",
            "Price":     price_str,
            "Available": f"{available}/{total}",
            "Rating":    rating_str,
        })

    df = pd.DataFrame(rows)

    # Display as an interactive, full-width table
    st.dataframe(df, use_container_width=True, hide_index=True)

    # 4. Metric cards — one row per event for a dashboard-style feel
    st.divider()
    st.subheader("🎟️ Ticket Availability at a Glance")

    cols = st.columns(len(sorted_events))
    for col, e in zip(cols, sorted_events):
        _, name, _, _, _, price, total, available, _, _ = e
        sold = total - available
        # st.metric shows a large KPI number with a delta indicator
        col.metric(
            label=name,
            value=f"{available} left",
            delta=f"{sold} sold",
            delta_color="inverse"   # red delta = more sold (capacity shrinking)
        )


def page_search_events():
    """
    Renders the 'Search Events' page with live filtering.

    Two-stage matching:
      Stage 1 — exact substring match (case-insensitive)
      Stage 2 — fuzzy fallback via levenshtein_distance() for typos

    CT Concept: Algorithm Design — both custom algorithms are used here.
    """
    st.header("🔍 Search Events")
    st.caption(
        "Type a keyword to filter events. "
        "Fuzzy (typo-tolerant) search activates automatically if no exact match is found."
    )

    # Fetch all events + their reviews in one pass
    all_events   = fetch_all_events()
    reviews_dict = fetch_reviews_dict()

    # --- Live search input --------------------------------------------------
    query = st.text_input("Search by event name:", placeholder="e.g. 'Animation' or 'anmation'")

    # --- Two-stage filtering ------------------------------------------------
    if query.strip() == "":
        # Empty query → show everything
        filtered = all_events
        st.info("Showing all events. Type above to filter.")
    else:
        q = query.strip().lower()

        # Stage 1: exact substring match
        filtered = [e for e in all_events if q in e[1].lower()]

        # Stage 2: fuzzy fallback — only triggers if Stage 1 found nothing
        #          and the query is at least 3 characters long
        if not filtered and len(q) >= 3:
            filtered = [
                e for e in all_events
                if levenshtein_distance(q, e[1].lower()) <= 3
            ]
            if filtered:
                st.warning(f"No exact match for **'{query}'** — showing fuzzy results instead.")

    # --- Render results -----------------------------------------------------
    if not filtered:
        st.error("No events matched your search.")
        return

    st.success(f"Found **{len(filtered)}** event(s).")

    for e in filtered:
        event_id, name, date, venue, directions, price, total, available, avg_rating, review_count = e

        price_str = "Free" if price == 0.00 else f"${price:.2f}"

        # Use an expander so each result is collapsible
        with st.expander(f"[{event_id}] {name.upper()}  —  {price_str}", expanded=True):
            col1, col2, col3 = st.columns(3)
            col1.write(f"📅 **Date:** {date}")
            col2.write(f"📍 **Venue:** {venue} ({directions})")
            col3.write(f"🎫 **Tickets:** {available}/{total}")

            if review_count > 0:
                st.write(f"⭐ Average Rating: **{avg_rating:.1f}/5** ({review_count} reviews)")
            else:
                st.write("⭐ No reviews yet.")

            # Show individual reviews if they exist
            if event_id in reviews_dict:
                st.markdown("**💬 User Reviews:**")
                for rating, comment in reviews_dict[event_id]:
                    stars   = "⭐" * rating
                    comment = comment if comment else "_No comment provided._"
                    st.markdown(f"- {stars} — {comment}")


def page_book_ticket():
    """
    Renders the 'Book Ticket' page.

    Uses st.form so the booking is only processed when the user
    explicitly clicks "Confirm Booking", preventing partial submissions
    caused by Streamlit's default re-run behaviour on every widget change.
    """
    st.header("🎫 Book a Ticket")
    st.caption("Only events with available tickets are shown.")

    available_events = fetch_available_events()

    if not available_events:
        st.warning("All events are currently sold out.")
        return

    # Build dropdown options: display label → event_id
    options   = {f"{name}  (${price:.2f})": eid for eid, name, price in available_events}

    # st.form batches all widget interactions — nothing is processed
    # until the submit button is clicked
    with st.form("booking_form", clear_on_submit=True):
        st.subheader("📋 Your Details")

        selected_label = st.selectbox("Choose an Event:", list(options.keys()))
        name_input     = st.text_input("Full Name:", placeholder="e.g. Tan Ah Kow")
        email_input    = st.text_input("NTU Email:", placeholder="student@e.ntu.edu.sg")
        qty_input      = st.number_input("Number of Tickets:", min_value=1, max_value=5, value=1)

        submitted = st.form_submit_button("✅ Confirm Booking", type="primary")

    if submitted:
        event_id       = options[selected_label]
        success, msg   = process_booking(name_input, email_input, event_id, qty_input)

        if success:
            st.success(msg)
            st.balloons()
        else:
            st.error(msg)


def page_leave_review():
    """
    Renders the 'Leave a Review' page.

    Reviews are gated: the reviewer's email must exist in the bookings
    table for the chosen event (verified inside post_review()).
    Uses st.form to batch input before submission.
    """
    st.header("⭐ Leave a Review")
    st.caption("Only verified attendees (those who booked a ticket) can leave a review.")

    all_events = fetch_all_event_names()
    options    = {name: eid for eid, name in all_events}

    with st.form("review_form", clear_on_submit=True):
        st.subheader("📝 Your Review")

        selected_event = st.selectbox("Event:", list(options.keys()))
        email_input    = st.text_input("Your NTU Email:", placeholder="student@e.ntu.edu.sg")
        rating_input   = st.slider("Rating:", min_value=1, max_value=5, value=5)
        comment_input  = st.text_input("Comment:", placeholder="e.g. Great event, learned a lot!")

        # Show a live star preview so the slider feels interactive
        st.write("Your rating preview: " + "⭐" * rating_input)

        submitted = st.form_submit_button("📬 Verify & Post Review", type="primary")

    if submitted:
        event_id     = options[selected_event]
        success, msg = post_review(event_id, email_input, rating_input, comment_input)

        if success:
            st.success(msg)
        else:
            st.error(msg)


def page_admin_dashboard():
    """
    Renders the Admin Dashboard, protected behind a password gate.

    Password is checked inside session_state so the admin stays
    authenticated across Streamlit reruns within the same browser session.
    Uses st.text_input(..., type="password") to mask the password field.
    """
    st.header("🛠️ Admin Dashboard")

    # --- Authentication gate ------------------------------------------------
    # st.session_state persists values across reruns (like a server-side session)
    if not st.session_state.get("is_admin", False):
        st.subheader("🔒 Admin Login")

        with st.form("admin_login_form"):
            pwd       = st.text_input("Password:", type="password",
                                      placeholder="Enter admin password")
            login_btn = st.form_submit_button("Login")

        if login_btn:
            # Hardcoded admin password — matches the original app
            if pwd == "woyaochixiaolongbao":
                st.session_state["is_admin"] = True
                st.rerun()   # Force a rerun so the dashboard renders immediately
            else:
                st.error("❌ Incorrect password.")
        return  # Stop rendering until authenticated

    # --- Logout button (shown once authenticated) ---------------------------
    if st.button("🔓 Logout"):
        st.session_state["is_admin"] = False
        st.rerun()

    # --- Stats panel --------------------------------------------------------
    st.subheader("📊 Ticket Sales Overview")
    stats = fetch_admin_stats()

    # Build a styled DataFrame for the sales table
    stats_df = pd.DataFrame(
        [(name, total, total - available, available) for name, total, available, _ in stats],
        columns=["Event", "Total Capacity", "Tickets Sold", "Remaining"]
    )
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    # Summary metric bar
    total_sold      = sum(row[3] for row in stats)
    total_remaining = sum(row[2] for row in stats)
    total_capacity  = sum(row[1] for row in stats)

    c1, c2, c3 = st.columns(3)
    c1.metric("🎟️ Total Capacity",  total_capacity)
    c2.metric("✅ Tickets Sold",    total_sold)
    c3.metric("⏳ Remaining",       total_remaining)

    # --- Capacity management panel ------------------------------------------
    st.divider()
    st.subheader("➕ Increase Event Capacity")

    all_events = fetch_all_event_names()
    options    = {name: eid for eid, name in all_events}

    with st.form("capacity_form"):
        chosen_event     = st.selectbox("Select Event:", list(options.keys()))
        additional_seats = st.number_input("Seats to Add:", min_value=1, max_value=200, value=10)
        add_btn          = st.form_submit_button("Add Seats", type="primary")

    if add_btn:
        increase_capacity(options[chosen_event], additional_seats)
        st.success(f"✅ Added {additional_seats} seat(s) to '{chosen_event}'.")
        st.rerun()   # Refresh stats panel to reflect the new capacity


# =============================================================================
# SECTION 6 — APP ENTRY POINT
# =============================================================================

def main():
    """
    Configures the Streamlit page and wires up the sidebar navigation.
    This function is the single entry point — it delegates all rendering
    to the individual page functions above (Decomposition).
    """
    # --- Global page config -------------------------------------------------
    st.set_page_config(
        page_title  = "ArtSync ADM",
        page_icon   = "🎨",
        layout      = "wide",
        initial_sidebar_state = "expanded",
    )

    # --- Ensure database + seed data exist before anything else -------------
    setup_database()

    # --- Sidebar navigation -------------------------------------------------
    with st.sidebar:
        st.image(
            "https://www.ntu.edu.sg/images/default-source/corporate/ntu_logo.png",
            width=160,
        )
        st.title("🎨 ArtSync ADM")
        st.caption("NTU College of Art, Design & Media")
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "📅 View Events",
                "🔍 Search Events",
                "🎫 Book Tickets",
                "⭐ Leave Review",
                "🛠️ Admin Dashboard",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("CV1014 Mini Project · ArtSync ADM")

    # --- Route to the correct page function ---------------------------------
    # This is a simple dispatch pattern — each branch calls one function
    if page == "📅 View Events":
        page_view_events()
    elif page == "🔍 Search Events":
        page_search_events()
    elif page == "🎫 Book Tickets":
        page_book_ticket()
    elif page == "⭐ Leave Review":
        page_leave_review()
    elif page == "🛠️ Admin Dashboard":
        page_admin_dashboard()


# Standard Python entry-point guard
if __name__ == "__main__":
    main()
