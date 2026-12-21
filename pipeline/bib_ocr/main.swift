import AVFoundation
import CoreImage
import Foundation
import Vision

struct Job {
    let frame: Int
    let boxes: [(member: String, rect: [Int])]
}

func loadJobs(_ path: String) throws -> [Int: Job] {
    let text = try String(contentsOfFile: path, encoding: .utf8)
    var jobs: [Int: Job] = [:]
    for line in text.split(separator: "\n") {
        let object = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
        let boxes = (object["boxes"] as! [[String: Any]]).map { ($0["m"] as! String, $0["r"] as! [Int]) }
        let frame = object["f"] as! Int
        jobs[frame] = Job(frame: frame, boxes: boxes)
    }
    return jobs
}

func mosaic(_ image: CIImage, _ boxes: [(member: String, rect: [Int])], cell: Double, gap: Double) -> CIImage {
    let height = Int(image.extent.height)
    let width = Double(boxes.count) * (cell + gap) + gap
    var canvas = CIImage(color: .white).cropped(to: CGRect(x: 0, y: 0, width: width, height: cell + 2 * gap))
    for (k, box) in boxes.enumerated() {
        let r = box.rect
        let rect = CGRect(x: r[0], y: height - r[3], width: r[2] - r[0], height: r[3] - r[1])
        let scale = min(cell / rect.width, cell / rect.height)
        let place = CGAffineTransform(translationX: -rect.minX, y: -rect.minY)
            .concatenating(CGAffineTransform(scaleX: scale, y: scale))
            .concatenating(CGAffineTransform(translationX: gap + Double(k) * (cell + gap), y: gap))
        canvas = image.cropped(to: rect).transformed(by: place).composited(over: canvas)
    }
    return canvas
}

func read(_ cg: CGImage) -> [VNRecognizedTextObservation]? {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["ja-JP"]
    request.usesLanguageCorrection = false
    do {
        try VNImageRequestHandler(cgImage: cg).perform([request])
        return request.results ?? []
    } catch {
        FileHandle.standardError.write(Data("vision error: \(error)\n".utf8))
        return nil
    }
}

func candidates(_ observation: VNRecognizedTextObservation) -> [[String: Any]] {
    observation.topCandidates(3).map { ["t": $0.string, "c": $0.confidence] }
}

func recognize(_ canvas: CIImage, count: Int, context: CIContext, cell: Double, gap: Double) -> [[[String: Any]]?] {
    var texts: [[[String: Any]]?] = Array(repeating: [], count: count)
    guard let cg = context.createCGImage(canvas, from: canvas.extent) else { return Array(repeating: nil, count: count) }
    if let observations = read(cg) {
        for observation in observations {
            let k = Int((observation.boundingBox.midX * canvas.extent.width - gap / 2) / (cell + gap))
            guard k >= 0, k < count else { continue }
            texts[k]! += candidates(observation)
        }
        return texts
    }
    for k in 0..<count {
        let rect = CGRect(x: gap / 2 + Double(k) * (cell + gap), y: 0, width: cell + gap, height: canvas.extent.height)
        guard let piece = context.createCGImage(canvas, from: rect) else { texts[k] = nil; continue }
        texts[k] = read(piece)?.flatMap(candidates)
    }
    return texts
}

let arguments = CommandLine.arguments
let jobs = try loadJobs(arguments[2])
let last = jobs.keys.max() ?? -1
let asset = AVURLAsset(url: URL(fileURLWithPath: arguments[1]))
let track = try await asset.loadTracks(withMediaType: .video)[0]
let reader = try AVAssetReader(asset: asset)
let output = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
reader.add(output)
reader.startReading()
FileManager.default.createFile(atPath: arguments[3], contents: nil)
let handle = FileHandle(forWritingAtPath: arguments[3])!
let context = CIContext()
let cell = 200.0
let gap = 60.0
var index = 0
while index <= last, let sample = output.copyNextSampleBuffer() {
    defer { index += 1 }
    guard let job = jobs[index], !job.boxes.isEmpty, let pixels = CMSampleBufferGetImageBuffer(sample) else { continue }
    let texts = recognize(mosaic(CIImage(cvPixelBuffer: pixels), job.boxes, cell: cell, gap: gap),
                          count: job.boxes.count, context: context, cell: cell, gap: gap)
    let results = job.boxes.enumerated().map { ["m": $1.member, "r": $1.rect, "x": texts[$0] ?? [], "error": texts[$0] == nil] as [String: Any] }
    handle.write(try JSONSerialization.data(withJSONObject: ["f": index, "o": results]) + Data("\n".utf8))
}
handle.closeFile()
if index <= last {
    FileHandle.standardError.write(Data("decoded \(index) of \(last + 1) frames\n".utf8))
    exit(1)
}
print("done", index)
