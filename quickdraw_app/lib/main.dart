import 'dart:math';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

// ─── Entry point ─────────────────────────────────────────────────────────────

void main() {
  runApp(const QuickDrawApp());
}

class QuickDrawApp extends StatelessWidget {
  const QuickDrawApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Quick, Draw!',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF7C4DFF),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
        scaffoldBackgroundColor: const Color(0xFF12121F),
      ),
      home: const DrawingScreen(),
    );
  }
}

// ─── Classifier ───────────────────────────────────────────────────────────────

class Classifier {
  Interpreter? _interp;
  List<String> _labels = [];

  Future<void> load() async {
    _interp = await Interpreter.fromAsset('assets/quickdraw_model.tflite');
    final raw = await rootBundle.loadString('assets/labels.txt');
    _labels = raw.trim().split('\n').map((l) => l.trim()).toList();
  }

  /// Returns top-5 (label, probability) sorted by probability descending.
  Future<List<MapEntry<String, double>>> classify(
    List<List<Offset>> strokes,
    double canvasW,
    double canvasH,
  ) async {
    if (_interp == null || strokes.isEmpty) return [];

    final flat = await _preprocess(strokes, canvasW, canvasH);

    // Shape [1, 28, 28, 1]
    final input = List.generate(
      1,
      (_) => List.generate(
        28,
        (y) => List.generate(28, (x) => [flat[y * 28 + x]]),
      ),
    );
    final output = [List<double>.filled(_labels.length, 0.0)];

    _interp!.run(input, output);

    final probs = List<double>.from(output[0] as List);
    final indexed = List.generate(
      probs.length,
      (i) => MapEntry(_labels[i], probs[i]),
    );
    indexed.sort((a, b) => b.value.compareTo(a.value));
    return indexed.take(5).toList();
  }

  // ── Pre-processing pipeline ──────────────────────────────────────────────

  Future<Float32List> _preprocess(
    List<List<Offset>> strokes,
    double canvasW,
    double canvasH,
  ) async {
    // 1. Bounding box over all stroke points
    var minX = double.infinity, minY = double.infinity;
    var maxX = double.negativeInfinity, maxY = double.negativeInfinity;
    for (final s in strokes) {
      for (final p in s) {
        if (p.dx < minX) minX = p.dx;
        if (p.dy < minY) minY = p.dy;
        if (p.dx > maxX) maxX = p.dx;
        if (p.dy > maxY) maxY = p.dy;
      }
    }

    // 2. Add ~10% padding on each side
    final bw = maxX - minX;
    final bh = maxY - minY;
    minX = max(0.0, minX - bw * 0.10);
    minY = max(0.0, minY - bh * 0.10);
    maxX = min(canvasW, maxX + bw * 0.10);
    maxY = min(canvasH, maxY + bh * 0.10);

    final cropW = maxX - minX;
    final cropH = maxY - minY;

    // 3. Scale to 28×28 preserving aspect ratio (letterbox with white)
    const ts = 28;
    final scale = ts / max(cropW, cropH);
    final scaledW = cropW * scale;
    final scaledH = cropH * scale;
    final offX = (ts - scaledW) / 2.0;
    final offY = (ts - scaledH) / 2.0;

    // 4. Render strokes onto a 28×28 white canvas
    final recorder = ui.PictureRecorder();
    final c = Canvas(recorder);

    // White background  (background value = 1.0 after /255)
    c.drawRect(
      Rect.fromLTWH(0, 0, ts.toDouble(), ts.toDouble()),
      Paint()..color = const Color(0xFFFFFFFF),
    );

    // Black strokes — scale stroke width proportionally (min 1.5 px)
    final sp = Paint()
      ..color = const Color(0xFF000000)
      ..strokeWidth = max(2.0, 2.5 * scale)
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..style = PaintingStyle.stroke;

    for (final stroke in strokes) {
      if (stroke.length < 2) {
        // Single tap — draw a tiny circle so something gets rendered
        final x = (stroke[0].dx - minX) * scale + offX;
        final y = (stroke[0].dy - minY) * scale + offY;
        c.drawCircle(
          Offset(x, y),
          max(1.0, 1.5 * scale),
          sp..style = PaintingStyle.fill,
        );
        sp.style = PaintingStyle.stroke;
        continue;
      }
      final path = Path()
        ..moveTo(
          (stroke[0].dx - minX) * scale + offX,
          (stroke[0].dy - minY) * scale + offY,
        );
      for (int i = 1; i < stroke.length; i++) {
        path.lineTo(
          (stroke[i].dx - minX) * scale + offX,
          (stroke[i].dy - minY) * scale + offY,
        );
      }
      c.drawPath(path, sp);
    }

    final pic = recorder.endRecording();
    final img = await pic.toImage(ts, ts);
    final bd = await img.toByteData(format: ui.ImageByteFormat.rawRgba);
    final px = bd!.buffer.asUint8List();

    final result = Float32List(ts * ts);
    for (int i = 0; i < ts * ts; i++) {
      result[i] = 1.0 - (px[i * 4] / 255.0);
    }
    return result;
  }
}

// ─── Drawing Screen ───────────────────────────────────────────────────────────

class DrawingScreen extends StatefulWidget {
  const DrawingScreen({super.key});
  @override
  State<DrawingScreen> createState() => _DrawingScreenState();
}

class _DrawingScreenState extends State<DrawingScreen> {
  final _clf = Classifier();
  final List<List<Offset>> _strokes = [];
  List<Offset> _current = [];
  List<MapEntry<String, double>> _preds = [];

  bool _loading = true;
  bool _classifying = false;

  // Canvas rendered at 360×360 logical pixels
  static const double _cw = 360;
  static const double _ch = 360;

  @override
  void initState() {
    super.initState();
    _clf.load().then((_) => setState(() => _loading = false));
  }

  Future<void> _classify() async {
    if (_strokes.isEmpty || _classifying) return;
    setState(() => _classifying = true);
    try {
      final r = await _clf.classify(_strokes, _cw, _ch);
      if (mounted) setState(() => _preds = r);
    } finally {
      if (mounted) setState(() => _classifying = false);
    }
  }

  void _clear() => setState(() {
        _strokes.clear();
        _current.clear();
        _preds.clear();
      });

  void _undo() {
    setState(() {
      if (_strokes.isNotEmpty) {
        _strokes.removeLast();
        _preds.clear();
      }
    });
    if (_strokes.isNotEmpty) _classify();
  }

  // ── Build ────────────────────────────────────────────────────────────────

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        backgroundColor: const Color(0xFF1E1E32),
        title: const Text(
          'Quick, Draw!',
          style: TextStyle(fontWeight: FontWeight.bold, letterSpacing: 1.2),
        ),
        centerTitle: true,
        actions: [
          IconButton(
            tooltip: 'Undo stroke',
            onPressed: _undo,
            icon: const Icon(Icons.undo),
          ),
          IconButton(
            tooltip: 'Clear canvas',
            onPressed: _clear,
            icon: const Icon(Icons.delete_sweep_outlined),
          ),
        ],
      ),
      body: _loading
          ? const Center(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  CircularProgressIndicator(),
                  SizedBox(height: 14),
                  Text(
                    'Loading model…',
                    style: TextStyle(color: Colors.white54),
                  ),
                ],
              ),
            )
          : SingleChildScrollView(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 20),
              child: Column(
                children: [
                  _buildHint(),
                  const SizedBox(height: 12),
                  _buildCanvas(),
                  const SizedBox(height: 12),
                  _buildControls(),
                  const SizedBox(height: 20),
                  _buildResults(),
                ],
              ),
            ),
    );
  }

  Widget _buildHint() {
    return Text(
      'Draw anything — classifies automatically after each stroke',
      textAlign: TextAlign.center,
      style:
          TextStyle(color: Colors.white.withValues(alpha: 0.40), fontSize: 13),
    );
  }

  Widget _buildCanvas() {
    return Center(
      child: Container(
        width: _cw,
        height: _ch,
        decoration: BoxDecoration(
          color: Colors.white,
          borderRadius: BorderRadius.circular(16),
          boxShadow: [
            BoxShadow(
              color: const Color(0xFF7C4DFF).withValues(alpha: 0.35),
              blurRadius: 24,
              spreadRadius: 2,
            ),
          ],
        ),
        child: ClipRRect(
          borderRadius: BorderRadius.circular(16),
          child: GestureDetector(
            onPanStart: (d) => setState(() => _current = [d.localPosition]),
            onPanUpdate: (d) => setState(() => _current.add(d.localPosition)),
            onPanEnd: (_) {
              if (_current.isNotEmpty) {
                setState(() {
                  _strokes.add(List.from(_current));
                  _current.clear();
                });
                _classify();
              }
            },
            child: CustomPaint(
              painter: _CanvasPainter(_strokes, _current),
              size: const Size(_cw, _ch),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildControls() {
    return Row(
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        _ActionBtn(
          label: 'Clear',
          icon: Icons.delete_outline,
          color: Colors.redAccent.shade400,
          onPressed: _clear,
        ),
        const SizedBox(width: 12),
        _ActionBtn(
          label: _classifying ? 'Thinking…' : 'Classify',
          icon: Icons.auto_awesome_outlined,
          color: const Color(0xFF7C4DFF),
          onPressed: _classifying ? null : _classify,
          loading: _classifying,
        ),
      ],
    );
  }

  Widget _buildResults() {
    if (_classifying && _preds.isEmpty) {
      return const Padding(
        padding: EdgeInsets.only(top: 24),
        child: CircularProgressIndicator(),
      );
    }
    if (_preds.isEmpty) {
      return Padding(
        padding: const EdgeInsets.only(top: 24),
        child: Text(
          _strokes.isEmpty
              ? 'Start drawing above!'
              : 'Tap Classify or finish a stroke',
          style: const TextStyle(color: Colors.white38, fontSize: 15),
        ),
      );
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        const Text(
          'Top Predictions',
          style: TextStyle(
            fontSize: 17,
            fontWeight: FontWeight.bold,
            color: Colors.white,
          ),
        ),
        const SizedBox(height: 10),
        ..._preds.asMap().entries.map(
              (e) => _PredTile(
                rank: e.key + 1,
                label: e.value.key,
                score: e.value.value,
              ),
            ),
      ],
    );
  }
}

// ─── Canvas Painter ───────────────────────────────────────────────────────────

class _CanvasPainter extends CustomPainter {
  final List<List<Offset>> strokes;
  final List<Offset> current;

  _CanvasPainter(this.strokes, this.current);

  static final _paint = Paint()
    ..color = Colors.black
    ..strokeWidth = 4.0
    ..strokeCap = StrokeCap.round
    ..strokeJoin = StrokeJoin.round
    ..style = PaintingStyle.stroke;

  @override
  void paint(Canvas canvas, Size size) {
    final all = [...strokes, if (current.isNotEmpty) current];
    for (final stroke in all) {
      if (stroke.isEmpty) continue;
      if (stroke.length == 1) {
        canvas.drawCircle(stroke[0], 2.5, _paint..style = PaintingStyle.fill);
        _paint.style = PaintingStyle.stroke;
        continue;
      }
      final path = Path()..moveTo(stroke[0].dx, stroke[0].dy);
      for (int i = 1; i < stroke.length; i++) {
        path.lineTo(stroke[i].dx, stroke[i].dy);
      }
      canvas.drawPath(path, _paint);
    }
  }

  @override
  bool shouldRepaint(_CanvasPainter old) => true;
}

// ─── Prediction Tile ──────────────────────────────────────────────────────────

class _PredTile extends StatelessWidget {
  final int rank;
  final String label;
  final double score;

  const _PredTile({
    required this.rank,
    required this.label,
    required this.score,
  });

  @override
  Widget build(BuildContext context) {
    final isTop = rank == 1;
    final pct = (score * 100).toStringAsFixed(1);
    final barColor = isTop ? Colors.amber : const Color(0xFF7C4DFF);

    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Row(
        children: [
          Container(
            width: 28,
            height: 28,
            decoration: BoxDecoration(
              color: isTop ? Colors.amber : Colors.white12,
              shape: BoxShape.circle,
            ),
            alignment: Alignment.center,
            child: Text(
              '$rank',
              style: TextStyle(
                fontSize: 12,
                fontWeight: FontWeight.bold,
                color: isTop ? Colors.black : Colors.white60,
              ),
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(
                      label,
                      style: TextStyle(
                        color: isTop ? Colors.amber : Colors.white,
                        fontWeight: isTop ? FontWeight.bold : FontWeight.normal,
                        fontSize: isTop ? 15 : 13,
                      ),
                    ),
                    Text(
                      '$pct%',
                      style: TextStyle(
                        color: isTop ? Colors.amber : Colors.white38,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 4),
                ClipRRect(
                  borderRadius: BorderRadius.circular(4),
                  child: LinearProgressIndicator(
                    value: score.clamp(0.0, 1.0),
                    backgroundColor: Colors.white10,
                    valueColor: AlwaysStoppedAnimation<Color>(barColor),
                    minHeight: isTop ? 8 : 6,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

// ─── Action Button ────────────────────────────────────────────────────────────

class _ActionBtn extends StatelessWidget {
  final String label;
  final IconData icon;
  final Color color;
  final VoidCallback? onPressed;
  final bool loading;

  const _ActionBtn({
    required this.label,
    required this.icon,
    required this.color,
    required this.onPressed,
    this.loading = false,
  });

  @override
  Widget build(BuildContext context) {
    return FilledButton.icon(
      onPressed: onPressed,
      icon: loading
          ? const SizedBox.square(
              dimension: 16,
              child: CircularProgressIndicator(
                strokeWidth: 2,
                color: Colors.white,
              ),
            )
          : Icon(icon),
      label: Text(label),
      style: FilledButton.styleFrom(
        backgroundColor: color,
        foregroundColor: Colors.white,
        padding: const EdgeInsets.symmetric(horizontal: 22, vertical: 12),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
      ),
    );
  }
}
