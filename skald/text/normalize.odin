package text

import "core:strconv"
import "core:strings"

// Normalises English text for synthesis: numbers, ordinals, years, dates,
// times, currency, percentages, units, abbreviations and symbols become
// words; everything is lowercased; punctuation that shapes speech
// (, . ? ! ; :) becomes separate tokens. The result is tokens separated by
// single spaces, e.g. "Dr. Smith paid $5.50 on March 3rd, 2021." gives
// "doctor smith paid five dollars fifty cents on march third , twenty twenty one .".
// Words keep inner apostrophes (don't); a final apostrophe (dogs') is
// dropped, which does not change the pronunciation. Inner hyphens separate
// words; other symbols are dropped.
normalize :: proc(input: string, allocator := context.allocator) -> string {
	src := ascii_fold(input, context.temp_allocator)
	defer delete(src, context.temp_allocator)
	raw := strings.fields(src, context.temp_allocator)
	defer delete(raw, context.temp_allocator)

	out := strings.builder_make(allocator)
	emit :: proc(out: ^strings.Builder, s: string) {
		if len(s) == 0 {
			return
		}
		if strings.builder_len(out^) > 0 {
			strings.write_byte(out, ' ')
		}
		strings.write_string(out, s)
	}

	for i := 0; i < len(raw); i += 1 {
		tok := raw[i]
		// leading brackets and quotes
		for len(tok) > 0 && strings.index_byte("\"'([{<", tok[0]) >= 0 && !(tok[0] == '\'' && len(tok) > 1 && is_digit(tok[1])) {
			tok = tok[1:]
		}
		// trailing punctuation, kept to emit after the word; a period that
		// belongs to an abbreviation or initialism stays with it
		trail_start := len(tok)
		for trail_start > 0 && strings.index_byte(",.?!;:\"')]}>", tok[trail_start - 1]) >= 0 {
			trail_start -= 1
		}
		core := tok[:trail_start]
		trail := tok[trail_start:]
		if len(trail) > 0 && trail[0] == '.' && (keeps_period(core) || is_number_abbreviation(core, raw, i)) {
			core = tok[:trail_start + 1]
			trail = trail[1:]
		}

		next := i + 1 < len(raw) ? strings.to_lower(strip_punct(raw[i + 1]), context.temp_allocator) : ""
		words, consumed_next := expand_token(core, next, context.temp_allocator)
		emit(&out, words)
		if consumed_next {
			i += 1
			// the next token's trailing punctuation still counts
			nt := raw[i]
			k := len(nt)
			for k > 0 && strings.index_byte(",.?!;:\"')]}>", nt[k - 1]) >= 0 {
				k -= 1
			}
			trail = nt[k:]
			if len(trail) > 0 && trail[0] == '.' && keeps_period(nt[:k]) {
				trail = trail[1:] // "a.m." keeps its period
			}
		}
		for c in transmute([]u8)trail {
			if _, is_symbol := punctuation_symbol(c); is_symbol {
				emit(&out, string([]u8{c}))
				break // one mark per token ("?!" reads as "?")
			}
		}
	}
	return strings.to_string(out)
}

// Expands one token (without surrounding punctuation) to lowercase words.
// `next` is the following token, lowercased; consumed reports that it was
// read as part of this one (a unit, "million", "pm").
@(private)
expand_token :: proc(tok: string, next: string, allocator := context.allocator) -> (words: string, consumed: bool) {
	b := strings.builder_make(allocator)
	if len(tok) == 0 {
		return "", false
	}
	lower := strings.to_lower(tok, context.temp_allocator)

	// currency: $5, $5.50, $1,000, £3, €2.5 million
	if sym, unit, sub, units, subs := currency_of(tok); sym != 0 {
		amount := tok[1:]
		if is_number(amount) {
			if scale, has_scale := scale_word(next); has_scale {
				write_number(&b, amount)
				strings.write_string(&b, " ")
				strings.write_string(&b, scale)
				strings.write_string(&b, " ")
				strings.write_string(&b, units)
				return strings.to_string(b), true
			}
			whole, frac := split_decimal(strip_commas(amount, context.temp_allocator))
			w, _ := strconv.parse_int(whole)
			cents := 0
			if len(frac) > 0 {
				f := frac
				if len(f) == 1 {
					f = strings.concatenate({f, "0"}, context.temp_allocator)
				}
				cents, _ = strconv.parse_int(f[:2])
			}
			if w > 0 || cents == 0 {
				write_cardinal(&b, w)
				strings.write_string(&b, " ")
				strings.write_string(&b, w == 1 ? unit : units)
			}
			if cents > 0 {
				if w > 0 {
					strings.write_string(&b, " ")
				}
				write_cardinal(&b, cents)
				strings.write_string(&b, " ")
				strings.write_string(&b, cents == 1 ? sub : subs)
			}
			return strings.to_string(b), false
		}
	}

	// percent: 5%, 3.5%
	if len(tok) > 1 && tok[len(tok) - 1] == '%' && is_number(tok[:len(tok) - 1]) {
		write_number(&b, tok[:len(tok) - 1])
		strings.write_string(&b, " percent")
		return strings.to_string(b), false
	}

	// time: 3:30, 10:05, 3:00 (+ am / pm, attached or as the next token)
	if h, m, suffix, is_time := parse_time(lower); is_time {
		write_cardinal(&b, h)
		switch {
		case m == 0 && suffix == "":
			strings.write_string(&b, " o'clock")
		case m == 0:
		case m < 10:
			strings.write_string(&b, " oh ")
			write_cardinal(&b, m)
		case:
			strings.write_string(&b, " ")
			write_cardinal(&b, m)
		}
		if suffix == "" && (next == "am" || next == "pm" || next == "a.m" || next == "p.m") {
			suffix = next
			consumed = true
		}
		if suffix != "" {
			strings.write_string(&b, suffix[0] == 'a' ? " a m" : " p m")
		}
		return strings.to_string(b), consumed
	}

	// numeric date: 3/14/2021, 12/25/99
	if mo, d, y, is_date := parse_slash_date(lower); is_date {
		strings.write_string(&b, MONTHS[mo - 1])
		strings.write_string(&b, " ")
		write_ordinal(&b, d)
		if y >= 0 {
			strings.write_string(&b, " ")
			write_year(&b, y)
		}
		return strings.to_string(b), false
	}

	// ordinal: 1st, 22nd, 103rd, 11th
	if n, is_ordinal := parse_ordinal(lower); is_ordinal {
		write_ordinal(&b, n)
		return strings.to_string(b), false
	}

	// decades: 1990s, 80s
	if len(lower) >= 3 && lower[len(lower) - 1] == 's' && all_digits(lower[:len(lower) - 1]) {
		digits := lower[:len(lower) - 1]
		if v, _ := strconv.parse_int(digits); (len(digits) == 4 && v % 10 == 0) || (len(digits) == 2 && v % 10 == 0) {
			if len(digits) == 4 {
				write_year(&b, v)
			} else {
				write_cardinal(&b, v)
			}
			plural_last_word(&b)
			return strings.to_string(b), false
		}
	}

	// numbers: years, plain integers, decimals, negatives, ranges, units
	if is_number(tok) {
		plain := strip_commas(tok, context.temp_allocator)
		if v, int_ok := strconv.parse_int(plain); int_ok && len(plain) == 4 && !strings.contains(tok, ",") && v >= 1100 && v <= 2099 {
			write_year(&b, v)
		} else {
			write_number(&b, tok)
		}
		if unit, unit_ok := unit_word(next, number_is_one(tok)); unit_ok {
			strings.write_string(&b, " ")
			strings.write_string(&b, unit)
			return strings.to_string(b), true
		}
		if scale, has_scale := scale_word(next); has_scale {
			strings.write_string(&b, " ")
			strings.write_string(&b, scale)
			return strings.to_string(b), true
		}
		return strings.to_string(b), false
	}
	if len(tok) > 1 && tok[0] == '-' && is_number(tok[1:]) {
		strings.write_string(&b, "minus ")
		write_number(&b, tok[1:])
		return strings.to_string(b), false
	}
	if dash := strings.index_byte(tok, '-'); dash > 0 && is_number(tok[:dash]) && is_number(tok[dash + 1:]) {
		write_number(&b, tok[:dash])
		strings.write_string(&b, " to ")
		write_number(&b, tok[dash + 1:])
		return strings.to_string(b), false
	}
	// a number with an attached unit: 5km, 10kg, 100ml
	if k := leading_digits(tok); k > 0 && k < len(tok) {
		if unit, unit_ok := unit_word(lower[k:], tok[:k] == "1"); unit_ok && is_number(tok[:k]) {
			write_number(&b, tok[:k])
			strings.write_string(&b, " ")
			strings.write_string(&b, unit)
			return strings.to_string(b), false
		}
	}
	// "No. 5" / "#5"
	if (lower == "no." || lower == "nos.") && len(next) > 0 && is_digit(next[0]) {
		return "number", false
	}
	if len(tok) > 1 && tok[0] == '#' && is_number(tok[1:]) {
		strings.write_string(&b, "number ")
		write_number(&b, tok[1:])
		return strings.to_string(b), false
	}

	// abbreviations and symbols
	if expansion, is_abbrev := abbreviation(lower); is_abbrev {
		return expansion, false
	}
	switch tok {
	case "&":
		return "and", false
	case "+":
		return "plus", false
	case "=":
		return "equals", false
	case "@":
		return "at", false
	case "%":
		return "percent", false
	case "-", "--":
		return "", false
	}
	// initialisms with periods: U.S., e.t.c. without a table entry -> letters
	if is_dotted_initialism(lower) {
		first := true
		for c in transmute([]u8)lower {
			if c != '.' {
				if !first {
					strings.write_byte(&b, ' ')
				}
				strings.write_byte(&b, c)
				first = false
			}
		}
		return strings.to_string(b), false
	}

	// a plain word: letters, digits mixed in (mp3 -> mp three), apostrophes
	// and inner hyphens kept, other symbols dropped
	return word_with_digits(lower, allocator), false
}

MONTHS := [12]string{"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"}

ABBREVIATIONS := [?][2]string {
	{"mr.",     "mister"},
	{"mrs.",    "missus"},
	{"ms.",     "miz"},
	{"dr.",     "doctor"},
	{"prof.",   "professor"},
	{"st.",     "saint"},
	{"jr.",     "junior"},
	{"sr.",     "senior"},
	{"mt.",     "mount"},
	{"ave.",    "avenue"},
	{"rd.",     "road"},
	{"blvd.",   "boulevard"},
	{"capt.",   "captain"},
	{"gen.",    "general"},
	{"gov.",    "governor"},
	{"sen.",    "senator"},
	{"rep.",    "representative"},
	{"lt.",     "lieutenant"},
	{"col.",    "colonel"},
	{"sgt.",    "sergeant"},
	{"co.",     "company"},
	{"corp.",   "corporation"},
	{"inc.",    "incorporated"},
	{"ltd.",    "limited"},
	{"dept.",   "department"},
	{"vs.",     "versus"},
	{"vs",      "versus"},
	{"etc.",    "et cetera"},
	{"e.g.",    "for example"},
	{"i.e.",    "that is"},
	{"approx.", "approximately"},
	{"jan.",    "january"},
	{"feb.",    "february"},
	{"mar.",    "march"},
	{"apr.",    "april"},
	{"aug.",    "august"},
	{"sep.",    "september"},
	{"sept.",   "september"},
	{"oct.",    "october"},
	{"nov.",    "november"},
	{"dec.",    "december"},
	{"a.m.",    "a m"},
	{"p.m.",    "p m"},
}

// The expansion of an abbreviation such as "dr." (lowercase, with its period).
abbreviation :: proc(s: string) -> (string, bool) {
	for e in ABBREVIATIONS {
		if e[0] == s {
			return e[1], true
		}
	}
	return "", false
}

// "No." or "Nos." before a number means "number".
@(private)
is_number_abbreviation :: proc(core: string, raw: []string, i: int) -> bool {
	lower := strings.to_lower(core, context.temp_allocator)
	defer delete(lower, context.temp_allocator)
	return (lower == "no" || lower == "nos") && i + 1 < len(raw) && len(raw[i + 1]) > 0 && (is_digit(raw[i + 1][0]) || raw[i + 1][0] == '#')
}

// Abbreviations and initialisms keep their final period (it is not the end
// of a sentence): a table entry, or letters separated by periods (u.s.).
@(private)
keeps_period :: proc(core: string) -> bool {
	lower := strings.to_lower(core, context.temp_allocator)
	defer delete(lower, context.temp_allocator)
	with_dot := strings.concatenate({lower, "."}, context.temp_allocator)
	defer delete(with_dot, context.temp_allocator)
	if _, ok := abbreviation(with_dot); ok {
		return true
	}
	return strings.contains(lower, ".") && is_dotted_initialism(with_dot)
}

@(private)
is_dotted_initialism :: proc(s: string) -> bool {
	// single letters each followed by a period: u.s., u.s.a.
	if len(s) < 4 || len(s) % 2 != 0 {
		return false
	}
	for i := 0; i < len(s); i += 2 {
		if !is_alpha(s[i]) || s[i + 1] != '.' {
			return false
		}
	}
	return true
}

// Cardinal words for n >= 0 ("one hundred twenty three"; no "and").
write_cardinal :: proc(b: ^strings.Builder, n: int) {
	ONES := [20]string{"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"}
	TENS := [10]string{"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
	SCALES := [5]string{"", "thousand", "million", "billion", "trillion"}
	if n < 0 {
		strings.write_string(b, "minus ")
		write_cardinal(b, -n)
		return
	}
	if n == 0 {
		strings.write_string(b, "zero")
		return
	}
	// groups of three digits, most significant first
	groups: [6]int
	count := 0
	for v := n; v > 0 && count < 6; v /= 1000 {
		groups[count] = v % 1000
		count += 1
	}
	first := true
	for gi := count - 1; gi >= 0; gi -= 1 {
		g := groups[gi]
		if g == 0 {
			continue
		}
		if !first {
			strings.write_byte(b, ' ')
		}
		first = false
		h, r := g / 100, g % 100
		if h > 0 {
			strings.write_string(b, ONES[h])
			strings.write_string(b, " hundred")
			if r > 0 {
				strings.write_byte(b, ' ')
			}
		}
		if r >= 20 {
			strings.write_string(b, TENS[r / 10])
			if r % 10 > 0 {
				strings.write_byte(b, ' ')
				strings.write_string(b, ONES[r % 10])
			}
		} else if r > 0 {
			strings.write_string(b, ONES[r])
		}
		if gi > 0 && gi < len(SCALES) {
			strings.write_byte(b, ' ')
			strings.write_string(b, SCALES[gi])
		}
	}
}

// Ordinal words for n >= 0 ("twenty first", "one hundredth").
write_ordinal :: proc(b: ^strings.Builder, n: int) {
	start := strings.builder_len(b^)
	write_cardinal(b, n)
	s := strings.to_string(b^)
	last_space := strings.last_index_byte(s[start:], ' ')
	last_start := last_space < 0 ? start : start + last_space + 1
	last := strings.clone(s[last_start:], context.temp_allocator)
	defer delete(last, context.temp_allocator)
	resize(&b.buf, last_start)
	irregular := ""
	switch last {
	case "one":
		irregular = "first"
	case "two":
		irregular = "second"
	case "three":
		irregular = "third"
	case "five":
		irregular = "fifth"
	case "eight":
		irregular = "eighth"
	case "nine":
		irregular = "ninth"
	case "twelve":
		irregular = "twelfth"
	}
	if irregular != "" {
		strings.write_string(b, irregular)
	} else if last[len(last) - 1] == 'y' {
		strings.write_string(b, last[:len(last) - 1])
		strings.write_string(b, "ieth")
	} else {
		strings.write_string(b, last)
		strings.write_string(b, "th")
	}
}

// A year as it is read: 1984 "nineteen eighty four", 1905 "nineteen oh
// five", 1900 "nineteen hundred", 2000 "two thousand", 2005 "two thousand
// five", 2021 "twenty twenty one". Other values are read as cardinals.
write_year :: proc(b: ^strings.Builder, y: int) {
	if y < 1000 || y > 9999 {
		write_cardinal(b, y)
		return
	}
	hi, lo := y / 100, y % 100
	switch {
	case y % 1000 == 0 || (y >= 2000 && y < 2010):
		write_cardinal(b, y)
	case lo == 0:
		write_cardinal(b, hi)
		strings.write_string(b, " hundred")
	case lo < 10:
		write_cardinal(b, hi)
		strings.write_string(b, " oh ")
		write_cardinal(b, lo)
	case:
		write_cardinal(b, hi)
		strings.write_byte(b, ' ')
		write_cardinal(b, lo)
	}
}

// A number token: integer with optional thousands commas, optional decimals
// read digit by digit ("three point one four").
@(private)
write_number :: proc(b: ^strings.Builder, tok: string) {
	plain := strip_commas(tok, context.temp_allocator)
	defer delete(plain, context.temp_allocator)
	whole, frac := split_decimal(plain)
	if len(whole) == 0 {
		strings.write_string(b, "zero")
	} else if len(whole) > 15 {
		// too long to read as a quantity: digit by digit
		for c, i in transmute([]u8)whole {
			if i > 0 {
				strings.write_byte(b, ' ')
			}
			write_cardinal(b, int(c - '0'))
		}
	} else {
		v, _ := strconv.parse_int(whole)
		write_cardinal(b, v)
	}
	if len(frac) > 0 {
		strings.write_string(b, " point")
		for c in transmute([]u8)frac {
			strings.write_byte(b, ' ')
			write_cardinal(b, int(c - '0'))
		}
	}
}

@(private)
plural_last_word :: proc(b: ^strings.Builder) {
	s := strings.to_string(b^)
	if strings.has_suffix(s, "y") {
		resize(&b.buf, len(s) - 1)
		strings.write_string(b, "ies")
	} else {
		strings.write_string(b, "s")
	}
}

@(private)
currency_of :: proc(tok: string) -> (sym: u8, unit, sub, units, subs: string) {
	if len(tok) < 2 {
		return
	}
	switch tok[0] {
	case '$':
		return '$', "dollar", "cent", "dollars", "cents"
	case 0x80: // euro sign after ascii_fold
		return 0x80, "euro", "cent", "euros", "cents"
	case 0x81: // pound sign after ascii_fold
		return 0x81, "pound", "penny", "pounds", "pence"
	}
	return
}

@(private)
scale_word :: proc(next: string) -> (string, bool) {
	switch next {
	case "thousand", "million", "billion", "trillion":
		return next, true
	}
	return "", false
}

@(private)
unit_word :: proc(unit: string, one: bool) -> (string, bool) {
	Unit :: struct {
		abbrev, singular, plural: string,
	}
	UNITS := [?]Unit {
		{"km", "kilometer", "kilometers"},
		{"m", "meter", "meters"},
		{"cm", "centimeter", "centimeters"},
		{"mm", "millimeter", "millimeters"},
		{"kg", "kilogram", "kilograms"},
		{"g", "gram", "grams"},
		{"mg", "milligram", "milligrams"},
		{"lb", "pound", "pounds"},
		{"lbs", "pound", "pounds"},
		{"oz", "ounce", "ounces"},
		{"ft", "foot", "feet"},
		{"mi", "mile", "miles"},
		{"mph", "mile per hour", "miles per hour"},
		{"km/h", "kilometer per hour", "kilometers per hour"},
		{"kph", "kilometer per hour", "kilometers per hour"},
		{"ml", "milliliter", "milliliters"},
		{"l", "liter", "liters"},
		{"hz", "hertz", "hertz"},
		{"khz", "kilohertz", "kilohertz"},
		{"mb", "megabyte", "megabytes"},
		{"gb", "gigabyte", "gigabytes"},
		{"kb", "kilobyte", "kilobytes"},
		{"ms", "millisecond", "milliseconds"},
		{"s", "second", "seconds"},
		{"h", "hour", "hours"},
		{"min", "minute", "minutes"},
	}
	for u in UNITS {
		if unit == u.abbrev {
			return one ? u.singular : u.plural, true
		}
	}
	return "", false
}

@(private)
number_is_one :: proc(tok: string) -> bool {
	return tok == "1"
}

@(private)
parse_time :: proc(s: string) -> (h, m: int, suffix: string, ok: bool) {
	t := s
	if strings.has_suffix(t, "am") || strings.has_suffix(t, "pm") {
		suffix = t[len(t) - 2:]
		t = t[:len(t) - 2]
	}
	colon := strings.index_byte(t, ':')
	if colon < 1 || colon > 2 || len(t) - colon != 3 || !all_digits(t[:colon]) || !all_digits(t[colon + 1:]) {
		return 0, 0, "", false
	}
	h, _ = strconv.parse_int(t[:colon])
	m, _ = strconv.parse_int(t[colon + 1:])
	if h > 24 || m > 59 {
		return 0, 0, "", false
	}
	return h, m, suffix, true
}

@(private)
parse_slash_date :: proc(s: string) -> (month, day, year: int, ok: bool) {
	parts := strings.split(s, "/", context.temp_allocator)
	defer delete(parts, context.temp_allocator)
	if len(parts) < 2 || len(parts) > 3 {
		return
	}
	for p in parts {
		if len(p) == 0 || !all_digits(p) {
			return
		}
	}
	month, _ = strconv.parse_int(parts[0])
	day, _ = strconv.parse_int(parts[1])
	year = -1
	if len(parts) == 3 {
		year, _ = strconv.parse_int(parts[2])
		if len(parts[2]) == 2 {
			year += year < 50 ? 2000 : 1900
		} else if len(parts[2]) != 4 {
			return 0, 0, 0, false
		}
	} else if len(parts[0]) > 2 || len(parts[1]) > 2 {
		return 0, 0, 0, false
	}
	if month < 1 || month > 12 || day < 1 || day > 31 {
		return 0, 0, 0, false
	}
	return month, day, year, true
}

@(private)
parse_ordinal :: proc(s: string) -> (n: int, ok: bool) {
	if len(s) < 3 {
		return
	}
	suffix := s[len(s) - 2:]
	digits := s[:len(s) - 2]
	if !all_digits(digits) {
		return
	}
	if suffix != "st" && suffix != "nd" && suffix != "rd" && suffix != "th" {
		return
	}
	n, _ = strconv.parse_int(digits)
	return n, true
}

// Digits with optional thousands commas and an optional decimal part.
@(private)
is_number :: proc(s: string) -> bool {
	if len(s) == 0 || !is_digit(s[0]) && !(s[0] == '.' && len(s) > 1 && is_digit(s[1])) {
		return false
	}
	seen_point := false
	for i in 0 ..< len(s) {
		c := s[i]
		switch {
		case is_digit(c):
		case c == ',' && !seen_point && i > 0 && i + 3 < len(s) + 0 && is_digit(s[i - 1]) && all_digits(s[i + 1:min(i + 4, len(s))]) && (i + 4 == len(s) || s[i + 4] == ',' || s[i + 4] == '.'):
		case c == '.' && !seen_point && i + 1 < len(s):
			seen_point = true
		case:
			return false
		}
	}
	return true
}

@(private)
split_decimal :: proc(s: string) -> (whole, frac: string) {
	if p := strings.index_byte(s, '.'); p >= 0 {
		return s[:p], s[p + 1:]
	}
	return s, ""
}

@(private)
strip_commas :: proc(s: string, allocator := context.allocator) -> string {
	out, _ := strings.remove_all(s, ",", allocator)
	return out
}

@(private)
strip_punct :: proc(s: string) -> string {
	t := s
	for len(t) > 0 && strings.index_byte(",.?!;:\"')]}>", t[len(t) - 1]) >= 0 {
		t = t[:len(t) - 1]
	}
	for len(t) > 0 && strings.index_byte("\"'([{<", t[0]) >= 0 {
		t = t[1:]
	}
	return t
}

@(private)
leading_digits :: proc(s: string) -> int {
	k := 0
	for k < len(s) && (is_digit(s[k]) || s[k] == '.') {
		k += 1
	}
	return k
}

// Letters, apostrophes and inner hyphens; digit runs inside a word are read
// as numbers and separated ("mp3" -> "mp three", "b2b" -> "b two b").
@(private)
word_with_digits :: proc(lower: string, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	i := 0
	for i < len(lower) {
		c := lower[i]
		switch {
		case is_digit(c):
			j := i
			for j < len(lower) && is_digit(lower[j]) {
				j += 1
			}
			if strings.builder_len(b) > 0 && b.buf[len(b.buf) - 1] != ' ' {
				strings.write_byte(&b, ' ')
			}
			write_number(&b, lower[i:j])
			if j < len(lower) {
				strings.write_byte(&b, ' ')
			}
			i = j
			continue
		case is_alpha(c):
			strings.write_byte(&b, c)
		case c == '\'' && i > 0 && i + 1 < len(lower) && is_alpha(lower[i - 1]):
			strings.write_byte(&b, c)
		case c == '-' && i > 0 && i + 1 < len(lower) && is_alpha(lower[i - 1]) && is_alpha(lower[i + 1]):
			strings.write_byte(&b, ' ') // hyphenated words are read as separate words
		case:
			if strings.builder_len(b) > 0 && b.buf[len(b.buf) - 1] != ' ' && i + 1 < len(lower) {
				strings.write_byte(&b, ' ')
			}
		}
		i += 1
	}
	return strings.trim_space(strings.to_string(b))
}

// Typographic characters to ASCII: curly quotes, dashes, ellipsis; the euro
// and pound signs to private single bytes (0x80, 0x81) that currency_of
// knows; other non-ASCII characters are dropped.
@(private)
ascii_fold :: proc(s: string, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	for r in s {
		switch r {
		case '‘', '’', 'ʼ':
			strings.write_byte(&b, '\'')
		case '“', '”':
			strings.write_byte(&b, '"')
		case '–', '—':
			strings.write_string(&b, " , ")
		case '…':
			strings.write_string(&b, ".")
		case '€':
			strings.write_byte(&b, 0x80)
		case '£':
			strings.write_byte(&b, 0x81)
		case ' ':
			strings.write_byte(&b, ' ')
		case:
			if r < 0x80 {
				strings.write_byte(&b, u8(r))
			}
		}
	}
	return strings.to_string(b)
}

@(private)
all_digits :: proc(s: string) -> bool {
	if len(s) == 0 {
		return false
	}
	for c in transmute([]u8)s {
		if !is_digit(c) {
			return false
		}
	}
	return true
}

@(private)
is_digit :: #force_inline proc(c: u8) -> bool {return c >= '0' && c <= '9'}

@(private)
is_alpha :: #force_inline proc(c: u8) -> bool {return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')}
