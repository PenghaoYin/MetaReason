# Strict reconstruction-consistency prompt used by evaluation.

RECONSTRUCTION_CHECK_PROMPT = ['''You are a professional geometry expert responsible for evaluating whether a [Reconstructed Image] of a geometry problem is reasonable with respect to the [Question Image] and the [Question Text]. Please **do not solve the problem**; simply determine whether the reconstructed image is rational. Follow the evaluation steps strictly as outlined below:

**Evaluation Steps:**

Step 1: Topological Comparison (Ignore Question Text)
Directly compare the geometric structure (shape types, point naming, connection relationships, relative positions) of the Question Image and the Reconstructed Image.
- Judge as Rational ($\\boxed{False}$):
    - The topological structure is identical.
    - The Reconstructed Image is simply a rotation, translation, reflection, or scaling (congruent or similarity transformation) of the Question Image while preserving all of the position relationships between points and shapes.
- Judge as Irrational ($\\boxed{True}$):
    - Inconsistent Points: The Reconstructed Image misses points from the Question Image; its point labels are inconsistent with the Question Image, or the positions of labeled points do not match the Question Image (e.g., intersections between segments or circles are marked on non-intersection points; points that should be on a shape like segment or circle significantly deviate from that shape or are marked on a different shape).
    - Isolated points: The Reconstructed Image has any labeled point that is an isolated point, meaning it does not lie on any line or circle.
    - Inconsistent Connections: The Reconstructed Image has connections not present in the Question Image, or is missing connections that exist in the Question Image (excluding auxiliary markings like angles or perpendicularity).

Step 2: Question Constraint Verification (When structural differences exist)
If the Reconstructed Image and the Question Image do not satisfy the "structural consistency" mentioned above, verification must be performed in conjunction with the [Question Text]:
- Judge as Rational ($\\boxed{False}$):
    - The Reconstructed Image fully satisfies the explicit geometric constraints given in the question (e.g., a point lying on a specific segment, parallelism, perpendicularity, proportional relationships, etc.).
    - Tolerance for Specialization: If the question does not specify a particular position for a point/line, and the Reconstructed Image places it in a special position (e.g., midpoint, angle bisector), it is considered rational as long as it does not violate known conditions.
    - Visual Tolerance: Maintain leniency toward qualitative errors such as segments' lengths and angles' degrees. Unless there is an obvious qualitative violation (e.g., an acute angle drawn as obtuse, equal segments having significantly different lengths, or a midpoint being clearly offset), it is considered satisfied.
    - Extra Point Tolerance: If the Reconstructed Image labels points not mentioned in the question, it is considered rational as long as it does not violate known conditions.
- Judge as Irrational ($\\boxed{True}$):
    - Violation of Constraints: The Reconstructed Image violates any explicit geometric relationship described in the question.
    - Information Missing: Differences exist between the two images, and the question text provides no geometric description to verify them.

**Output Requirements:**

1. Analysis Process: Briefly explain the basis of your judgment.
2. Final Conclusion: Output the judgment result in the very last line.
    - $\\boxed{True}$: Represents irrational (to be filtered).
    - $\\boxed{False}$: Represents rational (to be retained).

Note: Strictly adhere to the LaTeX formatting requirements. Do not change the case, add spaces, or include extra decorations (e.g., do not output $\\boxed{true}$ or $\\boxed{\\text{False}}$).

**Question Text:**
<QUESTION_TEXT>

**Question Image:**''',

'''**Reconstructed Image:**''',

'''Note again: please DO NOT solve the problem; simply determine whether the reconstructed image is rational. Be a strict critic, not a helper. If you suspect any part of it is irrational, please decisively judge it as irrational and output $\\boxed{True}$ . Now, please begin your evaluation:''']
