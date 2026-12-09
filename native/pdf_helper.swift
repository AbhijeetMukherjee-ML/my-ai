import Foundation
import PDFKit
import CoreGraphics
import CoreText
import AppKit

struct JSONError: Error {
    let message: String
}

func printJSON(_ obj: Any) {
    if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
       let str = String(data: data, encoding: .utf8) {
        print(str)
    } else {
        print("{\"ok\":false,\"error\":\"Failed to serialize JSON\"}")
    }
}

func failJSON(_ message: String) -> Never {
    printJSON(["ok": false, "error": message])
    exit(1)
}

func pageDictionary(for rect: CGRect) -> CFDictionary {
    var box = rect
    let data = Data(bytes: &box, count: MemoryLayout<CGRect>.size)
    return [kCGPDFContextMediaBox as String: data] as CFDictionary
}

func inspectPDF(inputPath: String) {
    let url = URL(fileURLWithPath: inputPath)
    guard let doc = PDFDocument(url: url) else {
        failJSON("Could not open PDF at \(inputPath)")
    }

    var pagesOut: [[String: Any]] = []
    for i in 0..<doc.pageCount {
        let page = doc.page(at: i)
        let text = page?.string ?? ""
        pagesOut.append([
            "page_number": i + 1,
            "text": text
        ])
    }

    let attrs = doc.documentAttributes ?? [:]
    let meta: [String: Any] = [
        "title": (attrs[PDFDocumentAttribute.titleAttribute] as? String) ?? "",
        "author": (attrs[PDFDocumentAttribute.authorAttribute] as? String) ?? "",
        "subject": (attrs[PDFDocumentAttribute.subjectAttribute] as? String) ?? ""
    ]

    printJSON([
        "ok": true,
        "page_count": doc.pageCount,
        "metadata": meta,
        "pages": pagesOut
    ])
}

func replaceInPDF(inputPath: String, outputPath: String, oldText: String, newText: String, targetPage: Int) {
    let inURL = URL(fileURLWithPath: inputPath)
    let outURL = URL(fileURLWithPath: outputPath)

    guard let doc = PDFDocument(url: inURL) else {
        failJSON("Could not open PDF at \(inputPath)")
    }
    guard !oldText.isEmpty else {
        failJSON("old_text cannot be empty")
    }

    let allSelections = doc.findString(oldText, withOptions: [.caseInsensitive])
    var selectionsByPage: [Int: [PDFSelection]] = [:]

    for sel in allSelections {
        for page in sel.pages {
            let idx = doc.index(for: page)
            if idx == NSNotFound { continue }
            let pageNum = idx + 1
            if targetPage > 0 && pageNum != targetPage { continue }
            selectionsByPage[idx, default: []].append(sel)
        }
    }

    if selectionsByPage.isEmpty {
        let scope = targetPage > 0 ? " on page \(targetPage)" : ""
        failJSON("Text '\(oldText)' not found in PDF\(scope)")
    }

    var defaultBox = doc.page(at: 0)?.bounds(for: .mediaBox) ?? CGRect(x: 0, y: 0, width: 612, height: 792)
    guard let ctx = CGContext(outURL as CFURL, mediaBox: &defaultBox, nil) else {
        failJSON("Failed to create PDF output context at \(outputPath)")
    }

    var totalReplacements = 0
    var modifiedPages: [Int] = []

    for i in 0..<doc.pageCount {
        guard let page = doc.page(at: i) else { continue }
        let mediaBox = page.bounds(for: .mediaBox)
        ctx.beginPDFPage(pageDictionary(for: mediaBox))

        ctx.saveGState()
        if mediaBox.origin != .zero {
            ctx.translateBy(x: -mediaBox.origin.x, y: -mediaBox.origin.y)
        }
        page.draw(with: .mediaBox, to: ctx)
        ctx.restoreGState()

        if let pageSelections = selectionsByPage[i], !pageSelections.isEmpty {
            modifiedPages.append(i + 1)
            for sel in pageSelections {
                let bounds = sel.bounds(for: page)
                let baseFontSize = min(max(bounds.height * 0.78, 8.0), 32.0)

                // Build initial attributed string to measure newText width
                var fontSize = baseFontSize
                var font = CTFontCreateWithName("Helvetica" as CFString, fontSize, nil)
                let textColor = CGColor(red: 0.05, green: 0.05, blue: 0.05, alpha: 1.0)
                var attrs: [NSAttributedString.Key: Any] = [
                    NSAttributedString.Key(kCTFontAttributeName as String): font,
                    NSAttributedString.Key(kCTForegroundColorAttributeName as String): textColor
                ]
                var attrStr = NSAttributedString(string: newText, attributes: attrs)
                var line = CTLineCreateWithAttributedString(attrStr)

                var ascent: CGFloat = 0
                var descent: CGFloat = 0
                var leading: CGFloat = 0
                var lineWidth = CGFloat(CTLineGetTypographicBounds(line, &ascent, &descent, &leading))

                let maxAllowedRight = mediaBox.maxX - 36.0
                let availableWidth = max(bounds.width, maxAllowedRight - bounds.minX)

                if lineWidth > availableWidth && availableWidth > 10.0 {
                    fontSize = max(7.0, fontSize * (availableWidth / lineWidth))
                    font = CTFontCreateWithName("Helvetica" as CFString, fontSize, nil)
                    attrs[NSAttributedString.Key(kCTFontAttributeName as String)] = font
                    attrStr = NSAttributedString(string: newText, attributes: attrs)
                    line = CTLineCreateWithAttributedString(attrStr)
                    lineWidth = CGFloat(CTLineGetTypographicBounds(line, &ascent, &descent, &leading))
                }

                let coverWidth = min(max(bounds.width, lineWidth) + 4.0, max(10.0, maxAllowedRight - bounds.minX + 2.0))
                let coverRect = CGRect(
                    x: bounds.minX - 1.5 - mediaBox.origin.x,
                    y: bounds.minY - 1.5 - mediaBox.origin.y,
                    width: coverWidth,
                    height: bounds.height + 3.0
                )

                ctx.saveGState()
                ctx.setFillColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0))
                ctx.fill(coverRect)

                let textHeight = ascent + descent
                let baselineY = (bounds.minY - mediaBox.origin.y) + max(0.0, (bounds.height - textHeight) / 2.0) + descent
                ctx.textMatrix = .identity
                ctx.textPosition = CGPoint(x: bounds.minX - mediaBox.origin.x, y: baselineY)
                CTLineDraw(line, ctx)
                ctx.restoreGState()

                totalReplacements += 1
            }
        }

        ctx.endPDFPage()
    }

    ctx.closePDF()

    printJSON([
        "ok": true,
        "replacements": totalReplacements,
        "pages_modified": modifiedPages
    ])
}

func buildAttributedDocumentString(title: String?, sections: [[String: String]], bodyContent: String?) -> NSAttributedString {
    let result = NSMutableAttributedString()
    let darkColor = CGColor(red: 0.08, green: 0.10, blue: 0.15, alpha: 1.0)
    let subColor = CGColor(red: 0.15, green: 0.25, blue: 0.45, alpha: 1.0)

    let titleFont = CTFontCreateWithName("Helvetica-Bold" as CFString, 18.0, nil)
    let headingFont = CTFontCreateWithName("Helvetica-Bold" as CFString, 13.5, nil)
    let bodyFont = CTFontCreateWithName("Helvetica" as CFString, 11.0, nil)

    let bodyParaStyle = NSMutableParagraphStyle()
    bodyParaStyle.lineSpacing = 4.0
    bodyParaStyle.paragraphSpacing = 8.0

    let headingParaStyle = NSMutableParagraphStyle()
    headingParaStyle.paragraphSpacingBefore = 10.0
    headingParaStyle.paragraphSpacing = 6.0

    if let t = title, !t.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        let titlePara = NSMutableParagraphStyle()
        titlePara.paragraphSpacing = 12.0
        let attr = NSAttributedString(string: t + "\n", attributes: [
            NSAttributedString.Key(kCTFontAttributeName as String): titleFont,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): subColor,
            .paragraphStyle: titlePara
        ])
        result.append(attr)
    }

    for sec in sections {
        if let h = sec["heading"], !h.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            result.append(NSAttributedString(string: h + "\n", attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): headingFont,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): subColor,
                .paragraphStyle: headingParaStyle
            ]))
        }
        if let c = sec["content"], !c.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            result.append(NSAttributedString(string: c + "\n", attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): bodyFont,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): darkColor,
                .paragraphStyle: bodyParaStyle
            ]))
        }
    }

    if let b = bodyContent, !b.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        result.append(NSAttributedString(string: b + "\n", attributes: [
            NSAttributedString.Key(kCTFontAttributeName as String): bodyFont,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): darkColor,
            .paragraphStyle: bodyParaStyle
        ]))
    }

    return result
}

func drawAttributedPages(ctx: CGContext, attrStr: NSAttributedString, pageRect: CGRect) -> Int {
    if attrStr.length == 0 {
        ctx.beginPDFPage(pageDictionary(for: pageRect))
        ctx.endPDFPage()
        return 1
    }

    let textRect = pageRect.insetBy(dx: 54.0, dy: 54.0)
    let framesetter = CTFramesetterCreateWithAttributedString(attrStr)
    var currentIndex = 0
    var pagesDrawn = 0

    while currentIndex < attrStr.length {
        ctx.beginPDFPage(pageDictionary(for: pageRect))
        ctx.saveGState()
        let path = CGPath(rect: textRect, transform: nil)
        let frame = CTFramesetterCreateFrame(framesetter, CFRangeMake(currentIndex, 0), path, nil)
        CTFrameDraw(frame, ctx)
        ctx.restoreGState()
        ctx.endPDFPage()

        pagesDrawn += 1
        let visible = CTFrameGetVisibleStringRange(frame)
        if visible.length <= 0 {
            break
        }
        currentIndex += visible.length
    }

    return pagesDrawn
}

func appendPagePDF(inputPath: String, outputPath: String, payloadPath: String) {
    let inURL = URL(fileURLWithPath: inputPath)
    let outURL = URL(fileURLWithPath: outputPath)
    let payloadURL = URL(fileURLWithPath: payloadPath)

    guard let doc = PDFDocument(url: inURL) else {
        failJSON("Could not open PDF at \(inputPath)")
    }
    guard let payloadData = try? Data(contentsOf: payloadURL),
          let payload = try? JSONSerialization.jsonObject(with: payloadData) as? [String: Any] else {
        failJSON("Could not read JSON payload at \(payloadPath)")
    }

    let heading = payload["heading"] as? String
    let content = payload["content"] as? String

    var letterBox = CGRect(x: 0, y: 0, width: 612, height: 792)
    guard let ctx = CGContext(outURL as CFURL, mediaBox: &letterBox, nil) else {
        failJSON("Failed to create PDF output context at \(outputPath)")
    }

    for i in 0..<doc.pageCount {
        guard let page = doc.page(at: i) else { continue }
        let mediaBox = page.bounds(for: .mediaBox)
        ctx.beginPDFPage(pageDictionary(for: mediaBox))
        ctx.saveGState()
        if mediaBox.origin != .zero {
            ctx.translateBy(x: -mediaBox.origin.x, y: -mediaBox.origin.y)
        }
        page.draw(with: .mediaBox, to: ctx)
        ctx.restoreGState()
        ctx.endPDFPage()
    }

    let sections: [[String: String]] = heading != nil ? [["heading": heading!, "content": content ?? ""]] : []
    let attrStr = buildAttributedDocumentString(title: nil, sections: sections, bodyContent: heading == nil ? content : nil)
    let added = drawAttributedPages(ctx: ctx, attrStr: attrStr, pageRect: letterBox)

    ctx.closePDF()

    printJSON([
        "ok": true,
        "pages_added": added,
        "total_pages": doc.pageCount + added
    ])
}

func createPDF(outputPath: String, payloadPath: String) {
    let outURL = URL(fileURLWithPath: outputPath)
    let payloadURL = URL(fileURLWithPath: payloadPath)

    guard let payloadData = try? Data(contentsOf: payloadURL),
          let payload = try? JSONSerialization.jsonObject(with: payloadData) as? [String: Any] else {
        failJSON("Could not read JSON payload at \(payloadPath)")
    }

    let title = payload["title"] as? String
    let content = payload["content"] as? String
    var sections: [[String: String]] = []
    if let rawSections = payload["sections"] as? [[String: Any]] {
        for s in rawSections {
            sections.append([
                "heading": (s["heading"] as? String) ?? "",
                "content": (s["content"] as? String) ?? ""
            ])
        }
    }

    var letterBox = CGRect(x: 0, y: 0, width: 612, height: 792)
    guard let ctx = CGContext(outURL as CFURL, mediaBox: &letterBox, nil) else {
        failJSON("Failed to create PDF output context at \(outputPath)")
    }

    let attrStr = buildAttributedDocumentString(title: title, sections: sections, bodyContent: content)
    let total = drawAttributedPages(ctx: ctx, attrStr: attrStr, pageRect: letterBox)
    ctx.closePDF()

    printJSON([
        "ok": true,
        "total_pages": total
    ])
}

func annotatePDF(inputPath: String, outputPath: String, pageNum: Int, noteText: String) {
    let inURL = URL(fileURLWithPath: inputPath)
    let outURL = URL(fileURLWithPath: outputPath)

    guard let doc = PDFDocument(url: inURL) else {
        failJSON("Could not open PDF at \(inputPath)")
    }
    guard pageNum >= 1 && pageNum <= doc.pageCount, let page = doc.page(at: pageNum - 1) else {
        failJSON("Invalid page number \(pageNum). Document has \(doc.pageCount) page(s).")
    }

    let pageBounds = page.bounds(for: .mediaBox)
    let width: CGFloat = min(210.0, max(120.0, pageBounds.width - 72.0))
    let height: CGFloat = 68.0
    let box = CGRect(
        x: max(pageBounds.minX + 24.0, pageBounds.maxX - width - 24.0),
        y: max(pageBounds.minY + 24.0, pageBounds.maxY - height - 24.0),
        width: width,
        height: height
    )

    let annotation = PDFAnnotation(bounds: box, forType: .freeText, withProperties: nil)
    annotation.contents = noteText
    annotation.color = NSColor(calibratedRed: 1.0, green: 0.96, blue: 0.65, alpha: 0.95)
    annotation.fontColor = NSColor(calibratedRed: 0.12, green: 0.12, blue: 0.15, alpha: 1.0)
    annotation.font = NSFont.systemFont(ofSize: 10.0)

    let border = PDFBorder()
    border.lineWidth = 1.0
    annotation.border = border

    page.addAnnotation(annotation)

    guard doc.write(to: outURL) else {
        failJSON("Failed to write annotated PDF to \(outputPath)")
    }

    printJSON([
        "ok": true,
        "page": pageNum
    ])
}

let args = CommandLine.arguments
if args.count < 2 {
    failJSON("Usage: pdf_helper <inspect|replace|append-page|create|annotate> ...")
}

let cmd = args[1]
switch cmd {
case "inspect":
    guard args.count >= 3 else { failJSON("Usage: pdf_helper inspect <input.pdf>") }
    inspectPDF(inputPath: args[2])
case "replace":
    guard args.count >= 6 else { failJSON("Usage: pdf_helper replace <input.pdf> <output.pdf> <old_text> <new_text> [page_num]") }
    let pageNum = args.count >= 7 ? (Int(args[6]) ?? 0) : 0
    replaceInPDF(inputPath: args[2], outputPath: args[3], oldText: args[4], newText: args[5], targetPage: pageNum)
case "append-page":
    guard args.count >= 5 else { failJSON("Usage: pdf_helper append-page <input.pdf> <output.pdf> <json_payload_path>") }
    appendPagePDF(inputPath: args[2], outputPath: args[3], payloadPath: args[4])
case "create":
    guard args.count >= 4 else { failJSON("Usage: pdf_helper create <output.pdf> <json_payload_path>") }
    createPDF(outputPath: args[2], payloadPath: args[3])
case "annotate":
    guard args.count >= 6 else { failJSON("Usage: pdf_helper annotate <input.pdf> <output.pdf> <page_num> <note_text>") }
    let p = Int(args[4]) ?? 1
    annotatePDF(inputPath: args[2], outputPath: args[3], pageNum: p, noteText: args[5])
default:
    failJSON("Unknown command: \(cmd)")
}
