import AppKit
import AVFoundation
import QuartzCore
import CoreGraphics

struct Beat: Decodable {
    let at: Double
    let settle: Double
    let caption: String
    let page: Int
    let rect: [Double]
    let passage: String
}
struct Chapter: Decodable {
    let key: String
    let title: String
    let section: String
    let group: String
    let start: Double
    let length: Double
    let beats: [Beat]
}
struct Story: Decodable { let chapters: [Chapter] }

let warm = NSColor(calibratedRed: 0.973, green: 0.965, blue: 0.937, alpha: 1)
let teal = NSColor(calibratedRed: 0.0, green: 0.42, blue: 0.38, alpha: 1)
let backing = NSColor(calibratedRed: 0.91, green: 0.925, blue: 0.91, alpha: 1)

final class PaperCanvas: NSView {
    var page: CGPDFPage?
    var pageSize = CGSize(width: 612, height: 792)
    var magnification: CGFloat = 1
    var focus = CGRect.zero
    var outline = true
    var origin: CGPoint {
        CGPoint(x: (bounds.width - pageSize.width * magnification) / 2,
                y: (bounds.height - pageSize.height * magnification) / 2)
    }
    override var isOpaque: Bool { true }
    override func draw(_ dirtyRect: NSRect) {
        backing.setFill()
        dirtyRect.fill()
        guard let pdf = page, let ctx = NSGraphicsContext.current?.cgContext else { return }
        let corner = origin
        ctx.saveGState()
        ctx.translateBy(x: corner.x, y: corner.y)
        ctx.scaleBy(x: magnification, y: magnification)
        ctx.setFillColor(NSColor.white.cgColor)
        ctx.fill(CGRect(origin: .zero, size: pageSize))
        ctx.drawPDFPage(pdf)
        if outline {
            let outer = focus.insetBy(dx: -2.5, dy: -1)
            ctx.setStrokeColor(teal.withAlphaComponent(0.78).cgColor)
            ctx.setLineWidth(1.5 / magnification)
            for (edge, direction) in [(outer.minX, CGFloat(1)), (outer.maxX, CGFloat(-1))] {
                ctx.move(to: CGPoint(x: edge + 4 * direction, y: outer.minY))
                ctx.addLine(to: CGPoint(x: edge, y: outer.minY))
                ctx.addLine(to: CGPoint(x: edge, y: outer.maxY))
                ctx.addLine(to: CGPoint(x: edge + 4 * direction, y: outer.maxY))
            }
            ctx.strokePath()
        }
        ctx.restoreGState()
    }
}

final class PaperPane: NSView {
    let document: CGPDFDocument
    let scroll = NSScrollView()
    let canvas = PaperCanvas()
    let heading = NSTextField(labelWithString: "")
    let pageButton = NSButton(title: "Full page", target: nil, action: nil)
    var selection: Beat?
    var whole = false
    private var lastSize = CGSize.zero
    override var isFlipped: Bool { true }
    init(document: CGPDFDocument) {
        self.document = document
        super.init(frame: .zero)
        appearance = NSAppearance(named: .aqua)
        wantsLayer = true
        layer?.backgroundColor = backing.cgColor
        heading.font = .systemFont(ofSize: 12, weight: .medium)
        heading.textColor = NSColor(calibratedRed: 0.10, green: 0.20, blue: 0.21, alpha: 1)
        heading.lineBreakMode = .byTruncatingTail
        pageButton.controlSize = .small
        pageButton.bezelStyle = .rounded
        pageButton.target = self
        pageButton.action = #selector(togglePage)
        pageButton.toolTip = "Switch between the paper passage and its full page (Z)"
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.autohidesScrollers = true
        scroll.scrollerStyle = .overlay
        scroll.drawsBackground = true
        scroll.backgroundColor = backing
        scroll.documentView = canvas
        for child in [scroll, heading, pageButton] { addSubview(child) }
    }
    required init?(coder: NSCoder) { fatalError() }
    override func layout() {
        super.layout()
        heading.frame = CGRect(x: 12, y: 10, width: max(60, bounds.width-105), height: 18)
        pageButton.frame = CGRect(x: max(85, bounds.width-88), y: 4, width: 82, height: 27)
        scroll.frame = CGRect(x: 0, y: 36, width: bounds.width, height: max(1,bounds.height-36))
        if lastSize != scroll.bounds.size { lastSize = scroll.bounds.size; refit() }
    }
    @objc func togglePage() {
        whole.toggle()
        pageButton.title = whole ? "Excerpt" : "Full page"
        refit()
    }
    func set(_ beat: Beat) {
        let previous = selection
        selection = beat
        heading.stringValue = "p. \(beat.page)   \(beat.passage)"
        if previous?.page != beat.page || previous?.rect != beat.rect { refit() }
    }
    func refit() {
        guard let selected=selection, selected.rect.count==4,
              let page=document.page(at: selected.page) else { return }
        let viewport=scroll.contentView.bounds.size
        guard viewport.width>45, viewport.height>70 else { return }
        let size=page.getBoxRect(.mediaBox).size
        let corners=selected.rect
        let region=CGRect(x: corners[0], y: Double(size.height)-corners[3],
                          width:corners[2]-corners[0], height:corners[3]-corners[1])
        let fullFit=min((viewport.width-20)/size.width,(viewport.height-18)/size.height)
        let detailFit=min((viewport.width-34)/region.width,(viewport.height-50)/region.height)
        let scale=whole ? fullFit : min(3.2,max(fullFit,detailFit))
        canvas.page=page; canvas.pageSize=size
        canvas.magnification=scale; canvas.focus=region
        canvas.frame=CGRect(x:0,y:0,width:max(viewport.width,size.width*scale+20),
                            height:max(viewport.height,size.height*scale+20))
        let ctr=whole ? CGPoint(x:size.width/2,y:size.height/2) : CGPoint(x:region.midX,y:region.midY)
        let x=canvas.origin.x+ctr.x*scale-viewport.width/2
        let y=canvas.origin.y+ctr.y*scale-viewport.height/2
        let pos=CGPoint(x:min(max(0,x),max(0,canvas.frame.width-viewport.width)),
                        y:min(max(0,y),max(0,canvas.frame.height-viewport.height)))
        scroll.contentView.scroll(to: pos)
        scroll.reflectScrolledClipView(scroll.contentView)
        canvas.needsDisplay=true
    }
}

final class FilmView: NSView {
    let videoLayer=AVPlayerLayer()
    override init(frame: NSRect) {
        super.init(frame:frame)
        wantsLayer=true
        layer?.backgroundColor=warm.cgColor
        videoLayer.videoGravity = .resizeAspect
        videoLayer.backgroundColor=warm.cgColor
        layer?.addSublayer(videoLayer)
    }
    required init?(coder: NSCoder) { fatalError() }
    override func layout() {
        super.layout()
        CATransaction.begin(); CATransaction.setDisableActions(true)
        videoLayer.frame=bounds
        CATransaction.commit()
    }
}

final class Stage: NSView {
    let paper: PaperPane
    let film=FilmView(frame:.zero)
    let controls=NSView()
    let divider=NSView()
    var showPaper=true { didSet{ needsLayout=true } }
    var showControls=true { didSet{ needsLayout=true } }
    var fraction: CGFloat=0.425
    override var isFlipped: Bool { true }
    init(paper: PaperPane) {
        self.paper=paper
        super.init(frame:.zero)
        [paper,film,divider,controls].forEach(addSubview)
        divider.wantsLayer=true; divider.layer?.backgroundColor=NSColor.separatorColor.cgColor
        controls.wantsLayer=true; controls.layer?.backgroundColor=NSColor.windowBackgroundColor.cgColor
    }
    required init?(coder:NSCoder) { fatalError() }
    override func layout() {
        super.layout()
        let bar:CGFloat=showControls ? 52 : 0
        controls.isHidden = !showControls
        controls.frame=CGRect(x:0,y:bounds.height-bar,width:bounds.width,height:bar)
        let split=showPaper ? floor(bounds.width*fraction) : 0
        paper.isHidden = !showPaper; divider.isHidden = !showPaper
        paper.frame=CGRect(x:0,y:0,width:split,height:bounds.height-bar)
        divider.frame=CGRect(x:split,y:0,width:1,height:bounds.height-bar)
        let x=showPaper ? split+1 : 0
        film.frame=CGRect(x:x,y:0,width:bounds.width-x,height:bounds.height-bar)
    }
}

final class Presenter: NSObject, NSApplicationDelegate, NSWindowDelegate {
    var chapters:[Chapter]=[]
    var resourceDir:URL!
    var window:NSWindow!
    var stage:Stage!
    let player=AVPlayer()
    let menu=NSPopUpButton(frame:.zero,pullsDown:false)
    let back=NSButton(title:"Back",target:nil,action:nil)
    let advance=NSButton(title:"Next reveal",target:nil,action:nil)
    let replay=NSButton(title:"Replay",target:nil,action:nil)
    let auto=NSButton(checkboxWithTitle:"Play through",target:nil,action:nil)
    let paperToggle=NSButton(checkboxWithTitle:"Paper",target:nil,action:nil)
    let status=NSTextField(labelWithString:"")
    var chapter=0
    var beat=0
    var group=""
    var generation=0
    var automatic=false
    var holding=false
    var busy=false
    var stopAt:Double=0
    var ready:NSKeyValueObservation?
    var tick:Any?
    var keyboard:Any?
    var endNotice:NSObjectProtocol?
    var testDirectory:URL?
    var lastError:String?
    var decodeOutput:AVPlayerItemVideoOutput?
    var current:Chapter{chapters[chapter]}
    var currentBeat:Beat{current.beats[beat]}

    func applicationDidFinishLaunching(_ notification:Notification) {
        let args=CommandLine.arguments
        if let i=args.firstIndex(of:"--self-test"), i+1<args.count {
            testDirectory=URL(fileURLWithPath:args[i+1],isDirectory:true)
        }
        do {
            resourceDir=Bundle.main.resourceURL!
            chapters=try JSONDecoder().decode(Story.self,from:Data(contentsOf:resourceDir.appendingPathComponent("story.json"))).chapters
            guard !chapters.isEmpty,let doc=CGPDFDocument(resourceDir.appendingPathComponent("paper.pdf") as CFURL) else {
                throw NSError(domain:"Paper",code:1,userInfo:[NSLocalizedDescriptionKey:"The paper could not be opened."])
            }
            stage=Stage(paper:PaperPane(document:doc))
            let screen=NSScreen.main?.visibleFrame ?? NSRect(x:0,y:0,width:1440,height:900)
            let w=testDirectory == nil ? min(1670,screen.width*0.95) : 1410
            let h=testDirectory == nil ? min(1030,screen.height*0.89) : 830
            window=NSWindow(contentRect:NSRect(x:0,y:0,width:w,height:h),styleMask:[.titled,.closable,.resizable,.miniaturizable],backing:.buffered,defer:false)
            window.title="Revisiting Reward Learning in Neural Bandit Committees"
            window.minSize=NSSize(width:810,height:510)
            window.contentView=stage; window.delegate=self
            window.isReleasedWhenClosed=false
            window.center()
            buildMenu(); buildControls()
            stage.layoutSubtreeIfNeeded()
            player.automaticallyWaitsToMinimizeStalling=false
            player.actionAtItemEnd = .pause
            player.isMuted=true
            stage.film.videoLayer.player=player
            tick=player.addPeriodicTimeObserver(forInterval:CMTime(value:1,timescale:30),queue:.main){ [weak self] time in self?.onTime(time.seconds) }
            endNotice=NotificationCenter.default.addObserver(forName:.AVPlayerItemDidPlayToEndTime,object:nil,queue:.main){[weak self] n in
                guard let s=self, let item=n.object as? AVPlayerItem, item === s.player.currentItem else {return}
                if !s.busy {s.holding=true; s.refresh()}
            }
            keyboard=NSEvent.addLocalMonitorForEvents(matching:.keyDown){[weak self] event in
                guard let s=self,event.window===s.window,event.modifierFlags.intersection([.command,.option,.control]).isEmpty else{return event}
                let shifted=event.modifierFlags.contains(.shift)
                switch event.keyCode {
                case 124: if !event.isARepeat { shifted ? s.skipChapter(1) : s.next() };return nil
                case 123: if !event.isARepeat { shifted ? s.skipChapter(-1) : s.previous() };return nil
                case 49: if !event.isARepeat {s.pauseOrResume()};return nil
                default:
                    switch event.charactersIgnoringModifiers?.lowercased() {
                    case "r":s.replayBeat();return nil
                    case "p":s.togglePaperFromKey();return nil
                    case "z":s.stage.paper.togglePage();return nil
                    case "h":s.stage.showControls.toggle();return nil
                    default:return event
                    }
                }
            }
            if testDirectory==nil {
                window.makeKeyAndOrderFront(nil); NSApp.activate(ignoringOtherApps:true)
            } else {
                NSApp.setActivationPolicy(.accessory)
            }
            playBeat(0,0)
            if testDirectory != nil { startChecks() }
        } catch { reportError(error.localizedDescription) }
    }

    func buildMenu(){
        let root=NSMenu()
        let application=NSMenuItem();root.addItem(application)
        let am=NSMenu();am.addItem(withTitle:"Quit Paper Walkthrough",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        application.submenu=am
        let view=NSMenuItem();root.addItem(view);view.title="View"
        let m=NSMenu(title:"View");view.submenu=m
        let open=m.addItem(withTitle:"Open the full paper in Preview",action:#selector(openPDF),keyEquivalent:"o");open.target=self
        let fs=m.addItem(withTitle:"Enter Full Screen",action:#selector(NSWindow.toggleFullScreen(_:)),keyEquivalent:"f");fs.keyEquivalentModifierMask=[.control,.command]
        NSApp.mainMenu=root
    }
    func buildControls(){
        for (i,ch) in chapters.enumerated() {
            if i>0 && ch.group != chapters[i-1].group {
                menu.menu?.addItem(.separator())
                menu.addItem(withTitle:"Professor Q&A");menu.lastItem?.isEnabled=false;menu.lastItem?.tag = -1
            }
            menu.addItem(withTitle:ch.title);menu.lastItem?.tag=i
        }
        menu.menu?.autoenablesItems=false
        menu.target=self;menu.action=#selector(pickChapter)
        menu.toolTip="Jump to a section or a professor Q&A animation"
        back.target=self;back.action=#selector(previous); back.toolTip="Previous reveal (←)"
        advance.target=self;advance.action=#selector(next);advance.toolTip="Next reveal (→). Shift–arrow changes chapter."
        replay.target=self;replay.action=#selector(replayBeat);replay.toolTip="Replay this reveal (R)"
        auto.target=self;auto.action=#selector(changeAuto);auto.toolTip="Play continuously at the timed presentation pace"
        paperToggle.state = .on;paperToggle.target=self;paperToggle.action=#selector(changePaper);paperToggle.toolTip="Show the linked paper (P)"
        for b in [back,advance,replay] {b.bezelStyle = .rounded; b.controlSize = .regular}
        status.font = .monospacedDigitSystemFont(ofSize:11,weight:.regular);status.textColor = .secondaryLabelColor
        let spacer=NSView()
        spacer.setContentHuggingPriority(.defaultLow,for:.horizontal)
        let row=NSStackView(views:[menu,status,spacer,paperToggle,auto,replay,back,advance])
        row.orientation = .horizontal; row.spacing=9;row.alignment = .centerY;row.distribution = .fill
        row.translatesAutoresizingMaskIntoConstraints=false
        stage.controls.addSubview(row)
        menu.setContentCompressionResistancePriority(.defaultLow,for:.horizontal)
        status.setContentCompressionResistancePriority(.defaultHigh,for:.horizontal)
        for button in [back,advance,replay,auto,paperToggle] {button.setContentCompressionResistancePriority(.required,for:.horizontal)}
        NSLayoutConstraint.activate([row.leadingAnchor.constraint(equalTo:stage.controls.leadingAnchor,constant:12),
          row.trailingAnchor.constraint(equalTo:stage.controls.trailingAnchor,constant:-12),row.centerYAnchor.constraint(equalTo:stage.controls.centerYAnchor),
          menu.widthAnchor.constraint(lessThanOrEqualToConstant:335),menu.widthAnchor.constraint(greaterThanOrEqualToConstant:156)])
    }
    @objc func openPDF(){NSWorkspace.shared.open(resourceDir.appendingPathComponent("paper.pdf"))}
    @objc func pickChapter(){let i=menu.selectedTag();if chapters.indices.contains(i){manual();playBeat(i,0)}}
    @objc func changePaper(){stage.showPaper=paperToggle.state == .on; stage.layoutSubtreeIfNeeded();stage.paper.refit()}
    func togglePaperFromKey(){paperToggle.state = paperToggle.state == .on ? .off : .on;changePaper()}
    func skipChapter(_ offset:Int){
        let i=chapter+offset
        guard chapters.indices.contains(i),chapters[i].group==group else{return}
        manual();playBeat(i,0)
    }
    func manual(){automatic=false;auto.state = .off}
    @objc func next(){
        manual()
        if beat+1<current.beats.count {playBeat(chapter,beat+1)}
        else if chapter+1<chapters.count && chapters[chapter+1].group==group {playBeat(chapter+1,0)}
    }
    @objc func previous(){
        manual()
        if beat>0 {playBeat(chapter,beat-1)}
        else if chapter>0 && chapters[chapter-1].group==group {let i=chapter-1;playBeat(i,chapters[i].beats.count-1)}
    }
    @objc func replayBeat(){manual();playBeat(chapter,beat)}
    @objc func changeAuto(){
        if auto.state == .on {
            automatic=true; holding=false
            if groupFinished { let i=chapters.firstIndex(where:{$0.group==group})!;playBeat(i,0);return }
            player.currentItem?.forwardPlaybackEndTime = .invalid
            if !busy {player.playImmediately(atRate:1)}
        } else {
            automatic=false
            let now=player.currentTime().seconds
            stopAt=current.start+currentBeat.settle+0.08
            if now>=stopAt {player.pause();holding=true}
            else {player.currentItem?.forwardPlaybackEndTime=cm(stopAt)}
        }
        refresh()
    }
    var groupFinished:Bool {
        let end=chapters.filter{$0.group==group}.map{$0.start+$0.length}.max() ?? 0
        return player.currentTime().seconds>=end-0.15
    }
    func pauseOrResume(){
        guard !busy else{return}
        if player.rate>0 { player.pause();holding=false }
        else if automatic && groupFinished { let i=chapters.firstIndex(where:{$0.group==group})!;playBeat(i,0) }
        else if holding && !automatic {replayBeat()}
        else {player.playImmediately(atRate:1)}
        refresh()
    }
    func cm(_ time:Double)->CMTime{CMTime(seconds:time,preferredTimescale:600)}
    func playBeat(_ ci:Int,_ bi:Int) {
        generation+=1;let id=generation
        busy=true; holding=false;player.pause()
        ready=nil
        chapter=ci;beat=bi
        let sc=current;let b=currentBeat
        let switchFilm=group != sc.group
        group=sc.group
        if switchFilm || player.currentItem==nil {
            let item=AVPlayerItem(url:resourceDir.appendingPathComponent(group=="talk" ? "talk.mp4" : "questions.mp4"))
            item.audioTimePitchAlgorithm = .timeDomain
            if testDirectory != nil {
                let out=AVPlayerItemVideoOutput(pixelBufferAttributes:[kCVPixelBufferPixelFormatTypeKey as String:kCVPixelFormatType_32BGRA])
                item.add(out);decodeOutput=out
            }
            player.replaceCurrentItem(with:item)
        }
        stage.paper.set(b); menu.selectItem(withTag:ci)
        stopAt=sc.start+b.settle+0.08
        refresh()
        guard let it=player.currentItem else{return}
        it.forwardPlaybackEndTime = automatic ? .invalid : cm(stopAt)
        func begin(){
            guard id==self.generation else{return}
            if it.status == .failed {self.reportError(it.error?.localizedDescription ?? "Movie playback failed.");return}
            guard it.status == .readyToPlay else{return}
            self.ready=nil
            self.player.seek(to:self.cm(sc.start+b.at),toleranceBefore:.zero,toleranceAfter:.zero){[weak self] finished in
                DispatchQueue.main.async {
                    guard let s=self,id==s.generation,finished else{return}
                    s.busy=false;s.player.playImmediately(atRate:1);s.refresh()
                }
            }
        }
        if it.status == .readyToPlay {begin()}
        else {
            ready=it.observe(\.status,options:[.initial,.new]){_,_ in DispatchQueue.main.async{begin()}}
        }
    }
    func onTime(_ time:Double){
        guard !busy,time.isFinite else{return}
        if automatic {
            let pool=chapters.indices.filter{chapters[$0].group==group}
            guard let i=pool.last(where:{chapters[$0].start<=time+0.001}) else{return}
            let sc=chapters[i]
            let b=sc.beats.lastIndex(where:{$0.at<=time-sc.start+0.001}) ?? 0
            if i != chapter || b != beat {chapter=i;beat=b;stage.paper.set(currentBeat);menu.selectItem(withTag:i);refresh()}
        } else if !holding && time>=stopAt-0.025 && time>=current.start+currentBeat.at {
            player.pause();holding=true;refresh()
        }
    }
    func refresh(){
        guard stage != nil else{return}
        status.stringValue=(current.group=="talk" ? "" : "Q&A  ")+"Reveal \(beat+1) / \(current.beats.count)"
        back.isEnabled=beat>0 || (chapter>0 && chapters[chapter-1].group==current.group)
        advance.isEnabled=beat+1<current.beats.count || (chapter+1<chapters.count && chapters[chapter+1].group==current.group)
    }
    func reportError(_ message:String){
        lastError=message
        if testDirectory != nil {fputs("TEST FAILED: \(message)\n",stderr);exit(2)}
        let a=NSAlert();a.messageText="The walkthrough could not open";a.informativeText=message;a.runModal();NSApp.terminate(nil)
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication)->Bool{true}
    func applicationWillTerminate(_ n:Notification){if let tick=tick {player.removeTimeObserver(tick)};if let k=keyboard {NSEvent.removeMonitor(k)};if let obs=endNotice{NotificationCenter.default.removeObserver(obs)}}

    // Exercise the actual player, page zoom, keyboard-equivalent navigation and group boundary.
    func waitUntil(_ label:String,_ condition:@escaping ()->Bool,then:@escaping ()->Void){
        let deadline=Date().addingTimeInterval(12)
        func poll(){
            if condition(){then();return}
            if Date()>deadline{self.reportError(label+" timed out");return}
            DispatchQueue.main.asyncAfter(deadline:.now()+0.08){poll()}
        }
        poll()
    }
    func snapshot(_ name:String){
        guard let folder=testDirectory, let it=player.currentItem else{return}
        do {
            let gen=AVAssetImageGenerator(asset:it.asset)
            gen.appliesPreferredTrackTransform=true
            let image=try gen.copyCGImage(at:player.currentTime(),actualTime:nil)
            let still=NSImageView(frame:stage.film.bounds);still.image=NSImage(cgImage:image,size:.zero)
            still.imageScaling = .scaleProportionallyUpOrDown
            stage.film.addSubview(still)
            defer{still.removeFromSuperview()}
            stage.layoutSubtreeIfNeeded();stage.displayIfNeeded()
            guard let rep=stage.bitmapImageRepForCachingDisplay(in:stage.bounds) else {throw NSError(domain:"Snapshot",code:1)}
            stage.cacheDisplay(in:stage.bounds,to:rep)
            try rep.representation(using:.png,properties:[:])!.write(to:folder.appendingPathComponent(name+".png"))
        } catch {reportError(error.localizedDescription)}
    }
    func startChecks(){
        waitUntil("initial play and freeze",{self.holding && self.player.currentTime().seconds>2.5}){
            self.playBeat(2,1)
            self.waitUntil("weight example",{self.holding && self.stage.paper.selection?.page==2 && abs(self.player.currentTime().seconds-77.58)<0.16}){
                self.snapshot("presenter-weights")
                self.next()
                self.waitUntil("advance",{self.beat==2 && self.holding}){
                    self.snapshot("presenter-weight-comparison")
                    self.previous()
                    self.waitUntil("reverse seek",{self.beat==1 && !self.busy}){
                        self.stage.paper.togglePage()
                        self.stage.paper.togglePage()
                        self.togglePaperFromKey();self.togglePaperFromKey()
                        self.playBeat(5,2)
                        self.waitUntil("paper and actual result",{self.holding && self.stage.paper.selection?.page==7}){
                            self.snapshot("presenter-results")
                            self.auto.state = .on;self.changeAuto()
                            self.player.seek(to:self.cm(216.15),toleranceBefore:.zero,toleranceAfter:.zero)
                            self.waitUntil("timed paper tracking",{self.chapter==6}){
                                self.manual();self.playBeat(7,2)
                                self.waitUntil("talk boundary",{!self.busy && !self.advance.isEnabled}){
                                    self.next()
                                    guard self.chapter==7 else{self.reportError("Q&A auto-opened");return}
                                    self.playBeat(8,1)
                                    self.waitUntil("Q&A movie and paper",{self.holding && self.stage.paper.selection?.page==6}){
                                        self.snapshot("presenter-questions")
                                        self.playBeat(0,0)
                                        self.waitUntil("return to main movie",{self.group=="talk" && !self.busy && self.stage.paper.selection?.page==1}){
                                            print("Passed native playback, automatic stops, forward/back, synchronized excerpts, full page, paper visibility, timed navigation, end-of-talk boundary and Q&A return.")
                                            NSApp.terminate(nil)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

let app=NSApplication.shared
let test=CommandLine.arguments.contains("--self-test")
app.setActivationPolicy(test ? .accessory : .regular)
let delegate=Presenter()
app.delegate=delegate
app.run()
