// The skald command-line tool. So far it only reports its version; the
// commands (prepare, train, record, clone, say, detect, eval) come with the
// work packages that build them.
package main

import skald "../../skald"
import "core:fmt"
import "core:os"

USAGE :: `usage: skald <command>

commands:
  --version   print the version
  --help      print this help
`

main :: proc() {
	args := os.args[1:]
	if len(args) == 0 {
		fmt.eprint(USAGE)
		os.exit(2)
	}
	switch args[0] {
	case "--version", "-v":
		fmt.printfln("skald %s", skald.VERSION)
	case "--help", "-h":
		fmt.print(USAGE)
	case:
		fmt.eprintfln("skald: unknown command %q", args[0])
		fmt.eprint(USAGE)
		os.exit(2)
	}
}
