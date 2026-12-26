"""Prompts for whole answers: four for each of eight everyday uses, written for this repository."""

PROMPTS = {
    "code": (
        "Write a Python function that reads a CSV file into a list of dictionaries, with a "
        "docstring.",
        "Write a C function that reverses a string in place and explain each line.",
        "Write a SQL query that finds the ten customers with the highest total orders in 2025.",
        "This JavaScript loop skips every second element while removing items from an array. "
        "Explain why and fix it: for (let i = 0; i < a.length; i++) "
        "{ if (a[i] < 0) a.splice(i, 1) }",
    ),
    "math": (
        "A train leaves at 9:40 and travels 210 km at 84 km/h. When does it arrive? "
        "Show the steps.",
        "Find all real solutions of x^2 - 5x + 6 = 0 and explain the method.",
        "A shirt costs 45 dollars after a discount of 25 percent. What did it cost before?",
        "How many different three-digit numbers can be made from the digits 1, 2, 3 and 4 without "
        "repeating a digit? Explain.",
    ),
    "writing": (
        "Write a short story about a sailor who finds an old map.",
        "Write a poem of four verses about the first snow of the year.",
        "Write a cover letter for a librarian who wants to work in a school.",
        "Describe a crowded market at sunrise in one long paragraph.",
    ),
    "explaining": (
        "Explain to a student why DRAM has to be refreshed.",
        "Explain how a refrigerator moves heat, without formulas.",
        "What is the difference between weather and climate?",
        "Why do we see lightning before we hear thunder?",
    ),
    "advice": (
        "What are the advantages and disadvantages of working from home?",
        "How should I prepare for a job interview at a small company?",
        "Give me a plan for learning to run five kilometres in eight weeks.",
        "Which things should I check before I buy a used bicycle?",
    ),
    "lists": (
        "List the planets of the solar system with their diameters and distances from the sun.",
        "Describe how to make bread at home, step by step.",
        "List ten common English idioms with their meanings.",
        "Write the numbers from one to fifty in words, one per line.",
    ),
    "rewriting": (
        "Summarize in three sentences: The city council met on Tuesday to discuss the new bridge. "
        "Engineers said the old one can carry traffic for five more years. Shop owners asked for a "
        "later start, because the work would close the main road. The council will vote in March.",
        "Turn this into a polite email: I can't come tomorrow, send me the notes, and move the "
        "call to Friday.",
        "Translate into French: The library opens at nine and closes at six, except on Sundays.",
        "Rewrite in the past tense: She walks to the station, buys a ticket, and waits for the "
        "train that takes her to the coast.",
    ),
    "Japanese": (
        "東京の冬の天気について、詳しく説明してください。",
        "初めて自転車で通勤する人に、気をつけることを教えてください。",
        "味噌汁の作り方を、順番に説明してください。",
        "本を読む習慣をつける方法を五つ挙げてください。",
    ),
}
