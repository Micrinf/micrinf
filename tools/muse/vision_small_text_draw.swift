import Foundation
import CoreGraphics
import CoreText
// (tools/muse/vision_small_text_spec.py writes the spec and facts.json; run: swiftc -O this.swift -o draw)
// draw <spec> <out.ppm> <width> <height>: spec lines "size<TAB>x<TAB>y<TAB>text" (y from the top)
let a = CommandLine.arguments
let w = Int(a[3])!, h = Int(a[4])!
let cs = CGColorSpaceCreateDeviceRGB()
let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
let text = try! String(contentsOfFile: a[1], encoding: .utf8)
for line in text.split(separator: "\n") {
    let f = line.split(separator: "\t", maxSplits: 3, omittingEmptySubsequences: false)
    let size = CGFloat(Double(f[0])!), x = CGFloat(Double(f[1])!), y = CGFloat(Double(f[2])!)
    let font = CTFontCreateWithName("AppleSDGothicNeo-Regular" as CFString, size, nil)
    let attr = NSAttributedString(string: String(f[3]), attributes: [NSAttributedString.Key(kCTFontAttributeName as String): font])
    let ctline = CTLineCreateWithAttributedString(attr)
    ctx.textPosition = CGPoint(x: x, y: CGFloat(h) - y - size)
    CTLineDraw(ctline, ctx)
}
let d = ctx.data!.assumingMemoryBound(to: UInt8.self)
var out = Data("P6\n\(w) \(h)\n255\n".utf8)
for i in 0..<(w * h) { out.append(d[i * 4]); out.append(d[i * 4 + 1]); out.append(d[i * 4 + 2]) }
try! out.write(to: URL(fileURLWithPath: a[2]))
