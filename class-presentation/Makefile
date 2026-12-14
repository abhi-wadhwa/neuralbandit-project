PYTHON ?= .venv/bin/python
MEDIA ?= files
PAPER := ../submission/paper.pdf

.PHONY: verify evidence movies guide slides presenter

verify:
	"$(PYTHON)" animation/verify_media.py "$(MEDIA)" "$(PAPER)"

build:
	mkdir -p build

evidence:
	"$(PYTHON)" animation/storyboard.py

movies: evidence | build
	"$(PYTHON)" animation/encode.py talk --output-dir build
	"$(PYTHON)" animation/encode.py questions --output-dir build
	"$(PYTHON)" animation/side_by_side.py talk "$(PAPER)" build build/panels/talk
	"$(PYTHON)" animation/side_by_side.py questions "$(PAPER)" build build/panels/questions

guide: evidence | build
	"$(PYTHON)" animation/guide.py --output "build/Paper walkthrough — speaker guide.pdf"

slides: | build
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build slides/five-minute-presentation.tex
	"$(PYTHON)" slides/make_notes.py --output build/class-presentation-cues.pdf

presenter: | build
	xcrun swiftc -swift-version 5 -target arm64-apple-macos13.0 -O animation/main.swift -o build/player-arm64
	xcrun swiftc -swift-version 5 -target x86_64-apple-macos13.0 -O animation/main.swift -o build/player-x64
	"$(PYTHON)" animation/package.py --output-dir build --media-dir "$(MEDIA)" --paper "$(PAPER)"
	ditto -c -k --norsrc --noextattr --keepParent "build/Neural Bandit Presenter.app" "build/Neural Bandit Presenter.zip"
