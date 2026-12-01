# --------------- Text-Level Cleaning Configs ----------------
CUSTOM_STOPWORDS = ["a", "an", "the", "mr", "miss", "ms", "mrs", "th"]

DATE_PATTERNS = [
    # 12/25/2023
    r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',                     
    # 2023-12-25
    r'\b\d{4}-\d{2}-\d{2}\b', 
    # Dec 25, 2023 / December 25 2023
    r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b',
    # 25 Dec 2023
    r'\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}\b', 
    # 3:45 PM (timestamps)
    r'\b\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?\b',
    # "3 hours ago"
    r'\b\d+\s+(?:minute|hour|day|week|month|year)s?\s+ago\b',
    # Weekday + abbreviated/full month date: "Wednesday, Oct. 23, 2013"
    r'\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*,\s*'
    r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b'
]

TEXT_METADATA_PATTERNS = [
    # "By John Smith" on its own line
    r'^\s*By\s+[A-Z][a-zA-Z.\-\' ]+(?:,\s*[A-Z][a-zA-Z.\-\' ]+)*\s*$',
    # "Published on"
    r'\bPublished\s*(?:on|:)?\s*',
    # "Updated on"
    r'\bUpdated\s*(?:on|:)?\s*',
    # "Last (U/u)pdated on"
    r'\bLast\s+[Uu]pdated\s*(?:on|:)?\s*',
    #  "[X] min read"
    r'\b\d+\s+min(?:ute)?\s+read\b',
    # copyright lines
    r'©\s*\d{4}.*?(?:\.|$)',
    r'\bAll [Rr]ights [Rr]eserved\b',
    # Continuation notes: "(Continued from page 20)" / "(Continued on page 5)"
    r'\(Continued\s+(?:from|on)\s+page\s+\d+\)',
    # Wire service datelines: "BISMARCK, N.D. (AP) --" or "NEW YORK (Reuters) —"
    r'\b[A-Z][A-Z\.\s]{2,25},?\s*[A-Z]{1,2}\.?[A-Z]?\.?\s*\((?:AP|Reuters|UPI|AFP)\)\s*[-–—]+\s*',
    # Version of above without the state abbreviated
    r'\b[A-Z][A-Z\.\s]{2,25}\s*\((?:AP|Reuters|UPI|AFP)\)\s*[-–—]+\s*', 
    # Volume/Issue: "Vol. 16--No. 99" / "Vol. 16, No. 99"
    r'\bVol\.?\s*\d+\s*[-–—,]*\s*No\.?\s*\d+\b',
    # Page position: "21 of 35"
    r'\b\d+\s+of\s+\d+\b'
]

JSON_LEAK_PATTERNS = [
    # catches window.__INITIAL_STATE__= ... (if underscores survived)
    r'window\.__[A-Za-z_]+__\s*=.*', 
    # KQED/WP-specific JSON keys
    r'\b(?:attachmentsReducer|imgSizes|mimeType|postThumbnail|fullWidth)\b.*',
]